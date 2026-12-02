"""KPI computation for completed or in-progress warehouse simulation runs."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import TYPE_CHECKING

from simulation.task import TaskStatus

if TYPE_CHECKING:
    from simulation.engine import SimulationEngine


@dataclass(frozen=True)
class SimulationMetrics:
    """Aggregated performance indicators for a single simulation run."""

    num_robots: int
    total_simulation_time: int
    total_tasks_generated: int
    completed_tasks: int
    pending_tasks: int
    failed_tasks: int
    average_delivery_time: float
    total_distance_travelled: int
    average_distance_per_delivery: float
    tasks_per_minute: float
    throughput: float
    throughput_per_100_steps: float
    task_completion_rate: float
    robot_utilization: float
    robot_efficiency: float
    individual_robot_efficiency: dict[str, float] = field(default_factory=dict)
    total_active_time: int = 0
    total_idle_time: int = 0
    total_waiting_time: int = 0
    average_waiting_time: float = 0.0
    collision_avoidance_events: int = 0
    deadlock_recovery_events: int = 0
    average_path_length: float = 0.0
    avg_turnaround_steps: float | None = None

    @property
    def total_steps(self) -> int:
        """Backward-compatible alias for `total_simulation_time`."""
        return self.total_simulation_time

    @property
    def total_tasks(self) -> int:
        """Backward-compatible alias for `total_tasks_generated`."""
        return self.total_tasks_generated

    @property
    def total_distance_moved(self) -> int:
        """Backward-compatible alias for `total_distance_travelled`."""
        return self.total_distance_travelled

    @property
    def total_wait_steps(self) -> int:
        """Backward-compatible alias for `total_waiting_time`."""
        return self.total_waiting_time

    @property
    def total_collisions_resolved(self) -> int:
        """Backward-compatible alias for `collision_avoidance_events`."""
        return self.collision_avoidance_events


class MetricsCalculator:
    """Computes operational KPIs directly from a SimulationEngine instance."""

    @staticmethod
    def compute(
        engine: SimulationEngine,
        ticks_per_minute: float = 60.0,
    ) -> SimulationMetrics:
        """Calculate all performance metrics from actual simulation state and history."""
        if ticks_per_minute <= 0:
            raise ValueError("ticks_per_minute must be positive.")

        tasks = list(engine.tasks.values())
        completed = [t for t in tasks if t.status == TaskStatus.COMPLETED]
        pending = sum(1 for t in tasks if t.status == TaskStatus.PENDING)
        failed = sum(1 for t in tasks if t.status == TaskStatus.FAILED)

        total_tasks_generated = len(tasks)
        completed_count = len(completed)
        total_simulation_time = engine.current_step
        num_robots = len(engine.robots)

        delivery_durations = [
            t.total_delivery_duration
            for t in completed
            if t.total_delivery_duration is not None
        ]
        average_delivery_time = (
            sum(delivery_durations) / completed_count if completed_count > 0 else 0.0
        )

        turnarounds = [
            t.turnaround_steps for t in completed if t.turnaround_steps is not None
        ]
        avg_turnaround = (
            sum(turnarounds) / len(turnarounds) if turnarounds else None
        )

        total_distance_travelled = sum(r.distance_travelled for r in engine.robots)
        average_distance_per_delivery = (
            total_distance_travelled / completed_count if completed_count > 0 else 0.0
        )

        throughput = (
            completed_count / total_simulation_time if total_simulation_time > 0 else 0.0
        )
        duration_minutes = total_simulation_time / ticks_per_minute
        tasks_per_minute = (
            completed_count / duration_minutes if duration_minutes > 0 else 0.0
        )
        throughput_per_100_steps = throughput * 100.0

        task_completion_rate = (
            (completed_count / total_tasks_generated) * 100.0
            if total_tasks_generated > 0
            else 0.0
        )

        # Active working time includes movement and collection/delivery processing only
        # (excludes idle time and waiting time, without double-counting arrival+action ticks).
        per_robot_active: dict[str, int] = {
            r.robot_id: (
                max(0, total_simulation_time - r.total_idle_time - r.wait_steps)
                if total_simulation_time > 0
                else max(0, r.total_active_time - r.wait_steps)
            )
            for r in engine.robots
        }
        total_active_time = sum(per_robot_active.values())
        total_idle_time = sum(r.total_idle_time for r in engine.robots)
        total_waiting_time = sum(r.wait_steps for r in engine.robots)
        average_waiting_time = (
            total_waiting_time / num_robots if num_robots > 0 else 0.0
        )

        total_available_robot_ticks = num_robots * total_simulation_time
        robot_utilization = (
            (total_active_time / total_available_robot_ticks) * 100.0
            if total_available_robot_ticks > 0
            else 0.0
        )
        robot_efficiency = (
            completed_count / total_active_time if total_active_time > 0 else 0.0
        )
        individual_robot_efficiency = {
            r.robot_id: round(
                r.tasks_completed / per_robot_active[r.robot_id], 4
            )
            if per_robot_active[r.robot_id] > 0
            else 0.0
            for r in engine.robots
        }

        deadlock_recoveries = (
            engine.controller.deadlock_recoveries if engine.controller is not None else 0
        )
        path_lengths = (
            engine.controller.planned_path_lengths if engine.controller is not None else []
        )
        average_path_length = (
            sum(path_lengths) / len(path_lengths) if path_lengths else 0.0
        )

        return SimulationMetrics(
            num_robots=num_robots,
            total_simulation_time=total_simulation_time,
            total_tasks_generated=total_tasks_generated,
            completed_tasks=completed_count,
            pending_tasks=pending,
            failed_tasks=failed,
            average_delivery_time=round(average_delivery_time, 4),
            total_distance_travelled=total_distance_travelled,
            average_distance_per_delivery=round(average_distance_per_delivery, 4),
            tasks_per_minute=round(tasks_per_minute, 4),
            throughput=round(throughput, 4),
            throughput_per_100_steps=round(throughput_per_100_steps, 4),
            task_completion_rate=round(task_completion_rate, 4),
            robot_utilization=round(robot_utilization, 4),
            robot_efficiency=round(robot_efficiency, 4),
            individual_robot_efficiency=individual_robot_efficiency,
            total_active_time=total_active_time,
            total_idle_time=total_idle_time,
            total_waiting_time=total_waiting_time,
            average_waiting_time=round(average_waiting_time, 4),
            collision_avoidance_events=engine.total_collisions_resolved,
            deadlock_recovery_events=deadlock_recoveries,
            average_path_length=round(average_path_length, 4),
            avg_turnaround_steps=round(avg_turnaround, 4) if avg_turnaround is not None else None,
        )
