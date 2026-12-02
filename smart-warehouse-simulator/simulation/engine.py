"""Core simulation engine managing state, stepping, task generation, and snapshots."""

from __future__ import annotations

import random
from dataclasses import dataclass, field

from simulation.controller import FleetController
from simulation.robot import Robot
from simulation.task import Task, TaskManager, TaskStatus
from simulation.warehouse import Position, Warehouse


@dataclass(frozen=True)
class SimulationConfig:
    """Configuration parameters for a simulation run."""

    num_robots: int = 5
    max_steps: int = 500
    task_arrival_rate: float = 0.4
    random_seed: int = 42
    auto_generate_tasks: bool = True
    deadlock_wait_threshold: int = 3


@dataclass(frozen=True)
class TickLogEntry:
    """Per-robot telemetry and event log recorded after each simulation tick."""

    tick: int
    robot_id: str
    position: Position
    status: str
    current_task_id: str | None
    distance_travelled: int
    task_completion_events: tuple[str, ...]
    waiting_event: bool


@dataclass(frozen=True)
class SimulationSnapshot:
    """Immutable snapshot of simulation state at a specific tick."""

    step: int
    robot_positions: dict[str, Position]
    robot_statuses: dict[str, str]
    pending_tasks: int
    in_progress_tasks: int
    completed_tasks: int
    collisions_resolved: int
    failed_tasks: int = 0


@dataclass
class SimulationEngine:
    """Discrete-step warehouse simulation engine decoupled from any UI."""

    warehouse: Warehouse
    controller: FleetController | None = None
    config: SimulationConfig = field(default_factory=SimulationConfig)

    current_step: int = 0
    robots: list[Robot] = field(default_factory=list)
    tasks: dict[str, Task] = field(default_factory=dict)
    task_manager: TaskManager = field(default_factory=TaskManager)
    history: list[SimulationSnapshot] = field(default_factory=list)
    tick_logs: list[TickLogEntry] = field(default_factory=list)
    total_collisions_resolved: int = 0

    def __post_init__(self) -> None:
        self._rng = random.Random(self.config.random_seed)
        self.task_manager.tasks = self.tasks
        if self.controller is None:
            from algorithms.astar import AStarPathfinder
            from algorithms.collision_avoidance import PriorityCollisionAvoidance
            from algorithms.task_assignment import FirstAvailableTaskAssigner

            self.controller = FleetController(
                warehouse=self.warehouse,
                pathfinder=AStarPathfinder(),
                task_assigner=FirstAvailableTaskAssigner(),
                collision_avoidance=PriorityCollisionAvoidance(),
                deadlock_wait_threshold=self.config.deadlock_wait_threshold,
            )

    def initialize_fleet(self) -> None:
        """Spawn the configured number of robots on walkable floor cells."""
        spawn_cells = self.warehouse.get_walkable_spawn_positions()
        if self.config.num_robots > len(spawn_cells):
            raise ValueError(
                f"Cannot spawn {self.config.num_robots} robots; only {len(spawn_cells)} "
                "walkable cells available."
            )
        self.robots = [
            Robot(robot_id=f"R-{idx + 1}", position=spawn_cells[idx])
            for idx in range(self.config.num_robots)
        ]

    def add_task(self, task: Task) -> None:
        """Register a new fulfillment task in the simulation."""
        self.task_manager.register_task(task, warehouse=self.warehouse)

    def generate_task(self) -> Task | None:
        """Generate a new collection task for an available product using the seeded RNG."""
        return self.task_manager.generate_task(
            self.warehouse,
            self.current_step,
            rng=self._rng,
        )

    def step(self) -> SimulationSnapshot:
        """Advance the simulation by one discrete tick and record a snapshot."""
        self.current_step += 1
        if (
            self.config.auto_generate_tasks
            and self.config.task_arrival_rate > 0
            and self._rng.random() < self.config.task_arrival_rate
        ):
            self.generate_task()

        assert self.controller is not None
        conflicts = self.controller.step(self.current_step, self.robots, self.tasks)

        for task in self.tasks.values():
            if task.status == TaskStatus.FAILED:
                self.task_manager.record_failure(task, warehouse=self.warehouse)

        self.total_collisions_resolved += conflicts
        self._record_tick_logs()
        snapshot = self.get_snapshot(conflicts)
        self.history.append(snapshot)
        return snapshot

    def _record_tick_logs(self) -> None:
        """Record per-robot state, distance, completion events, and waiting events for this tick."""
        from simulation.robot import RobotStatus

        completed_by_robot: dict[str, list[str]] = {}
        step = self.current_step
        for t in self.tasks.values():
            if t.completed_step == step and t.assigned_robot_id is not None:
                completed_by_robot.setdefault(t.assigned_robot_id, []).append(t.task_id)

        for robot in self.robots:
            completed_here = tuple(completed_by_robot.get(robot.robot_id, ()))
            self.tick_logs.append(
                TickLogEntry(
                    tick=step,
                    robot_id=robot.robot_id,
                    position=robot.position,
                    status=robot.status.value,
                    current_task_id=robot.current_task_id,
                    distance_travelled=robot.distance_travelled,
                    task_completion_events=completed_here,
                    waiting_event=(robot.status == RobotStatus.WAITING),
                )
            )

    def run(self, steps: int | None = None) -> list[SimulationSnapshot]:
        """Run the simulation for `steps` ticks (defaults to `config.max_steps`)."""
        target_steps = steps if steps is not None else self.config.max_steps
        for _ in range(target_steps):
            self.step()
        return self.history

    def get_snapshot(self, collisions_resolved: int = 0) -> SimulationSnapshot:
        """Build an immutable snapshot of the current simulation state."""
        pending = 0
        in_progress = 0
        completed = 0
        failed = 0
        for t in self.tasks.values():
            status = t.status
            if status == TaskStatus.PENDING:
                pending += 1
            elif status == TaskStatus.ASSIGNED or status == TaskStatus.IN_PROGRESS:
                in_progress += 1
            elif status == TaskStatus.COMPLETED:
                completed += 1
            elif status == TaskStatus.FAILED:
                failed += 1
        return SimulationSnapshot(
            step=self.current_step,
            robot_positions={r.robot_id: r.position for r in self.robots},
            robot_statuses={r.robot_id: r.status.value for r in self.robots},
            pending_tasks=pending,
            in_progress_tasks=in_progress,
            completed_tasks=completed,
            collisions_resolved=collisions_resolved,
            failed_tasks=failed,
        )

    def get_statistics(self) -> dict[str, int | float]:
        """Return aggregate simulation and task performance statistics."""
        completed = [t for t in self.tasks.values() if t.status == TaskStatus.COMPLETED]
        failed = [t for t in self.tasks.values() if t.status == TaskStatus.FAILED]
        durations = [t.total_delivery_duration for t in completed if t.total_delivery_duration is not None]
        return {
            "total_steps": self.current_step,
            "total_tasks": len(self.tasks),
            "completed_tasks": len(completed),
            "failed_tasks": len(failed),
            "products_collected": sum(1 for p in self.warehouse.products.values() if p.collected),
            "products_delivered": sum(1 for p in self.warehouse.products.values() if p.delivered),
            "total_distance_travelled": sum(r.distance_travelled for r in self.robots),
            "avg_delivery_duration": sum(durations) / len(durations) if durations else 0.0,
            "collisions_resolved": self.total_collisions_resolved,
            "deadlock_recoveries": self.controller.deadlock_recoveries if self.controller else 0,
        }
