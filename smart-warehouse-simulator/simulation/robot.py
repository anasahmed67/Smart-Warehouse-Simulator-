"""Autonomous robot state, movement, and telemetry tracking."""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass, field
from enum import Enum
from typing import TYPE_CHECKING

from simulation.warehouse import Position

if TYPE_CHECKING:
    from algorithms.astar import Pathfinder
    from simulation.warehouse import Warehouse


class RobotStatus(str, Enum):
    """Operational states of an autonomous warehouse robot."""

    IDLE = "idle"
    MOVING_TO_PRODUCT = "moving_to_product"
    COLLECTING = "collecting"
    MOVING_TO_PACKING = "moving_to_packing"
    DELIVERING = "delivering"
    WAITING = "waiting"
    COMPLETED = "completed"

    # Backward-compatible aliases for fleet controller & collision tests
    MOVING_TO_PICKUP = "moving_to_product"
    CARRYING_TO_DROPOFF = "moving_to_packing"


@dataclass
class Robot:
    """Represents a single autonomous fulfillment robot on the 2D grid."""

    robot_id: str
    position: Position
    destination: Position | None = None
    path: deque[Position] = field(default_factory=deque)
    status: RobotStatus = RobotStatus.IDLE
    current_task_id: str | None = None

    # Telemetry & discrete simulation tick counters
    distance_travelled: int = 0
    tasks_completed: int = 0
    total_active_time: int = 0
    total_idle_time: int = 0
    wait_steps: int = 0
    products_collected: int = 0
    ticks_elapsed: int = 0

    # Configurable discrete-tick action durations
    collection_ticks: int = 2
    delivery_ticks: int = 2
    action_ticks_remaining: int = 0
    consecutive_waits: int = 0
    resume_status: RobotStatus | None = None

    def __post_init__(self) -> None:
        self._initial_position: Position = self.position

    @property
    def assigned_task(self) -> str | None:
        """Alias for `current_task_id`."""
        return self.current_task_id

    @assigned_task.setter
    def assigned_task(self, value: str | None) -> None:
        self.current_task_id = value

    @property
    def steps_moved(self) -> int:
        """Backward-compatible alias for `distance_travelled`."""
        return self.distance_travelled

    @steps_moved.setter
    def steps_moved(self, value: int) -> None:
        self.distance_travelled = value

    @property
    def idle_steps(self) -> int:
        """Backward-compatible alias for `total_idle_time`."""
        return self.total_idle_time

    @idle_steps.setter
    def idle_steps(self, value: int) -> None:
        self.total_idle_time = value

    @property
    def is_available(self) -> bool:
        """Return True if the robot is idle/completed and ready for task assignment."""
        return (
            self.status in (RobotStatus.IDLE, RobotStatus.COMPLETED)
            and self.current_task_id is None
        )

    def assign_destination(
        self,
        destination: Position,
        task_id: str | None = None,
        status: RobotStatus | None = None,
    ) -> None:
        """Assign a target destination, optional task ID, and optional status."""
        self.destination = destination
        if task_id is not None:
            self.current_task_id = task_id
        if status is not None:
            self.status = status
            self.resume_status = None
        self.consecutive_waits = 0

    def set_path(self, positions: list[Position]) -> None:
        """Assign a planned path (excluding current position if duplicated at index 0)."""
        self.path.clear()
        if positions and positions[0] == self.position:
            self.path.extend(positions[1:])
        else:
            self.path.extend(positions)

    def request_path(
        self,
        warehouse: Warehouse,
        pathfinder: Pathfinder | None = None,
        destination: Position | None = None,
    ) -> list[Position]:
        """Calculate and store a path from the robot's current position to its destination.

        If `destination` is provided, updates `self.destination` first.
        Defaults to `AStarPathfinder` when `pathfinder` is not specified.
        """
        if destination is not None:
            self.destination = destination
        if self.destination is None:
            raise ValueError(f"Robot {self.robot_id} has no destination assigned.")

        if pathfinder is None:
            from algorithms.astar import AStarPathfinder

            pathfinder = AStarPathfinder()

        planned = pathfinder.find_path(warehouse, self.position, self.destination)
        self.set_path(planned)
        return planned

    def peek_next_position(self) -> Position | None:
        """Return the next planned position without advancing."""
        return self.path[0] if self.path else None

    @staticmethod
    def _is_orthogonal_step(origin: Position, target: Position) -> bool:
        """Return True if `target` is exactly one orthogonal cell away from `origin`."""
        dr = abs(target[0] - origin[0])
        dc = abs(target[1] - origin[1])
        return dr + dc == 1

    def update_position(
        self,
        new_position: Position,
        warehouse: Warehouse | None = None,
        allow_goal: Position | None = None,
    ) -> bool:
        """Validate and apply a single orthogonal step to `new_position`.

        Returns True if the move succeeded; otherwise keeps the current position and returns False.
        """
        if not self._is_orthogonal_step(self.position, new_position):
            return False
        if warehouse is not None and not warehouse.is_walkable(new_position, allow_goal=allow_goal):
            return False

        self.position = new_position
        self.distance_travelled += 1
        return True

    def move(
        self,
        warehouse: Warehouse,
        next_pos: Position | None = None,
        allow_goal: Position | None = None,
    ) -> bool:
        """Move one cell horizontally or vertically within `warehouse`.

        Uses `next_pos` if provided, otherwise pops from `self.path` on success.
        Maintains current position and returns False if the move is invalid.
        """
        from_path = next_pos is None
        target = self.peek_next_position() if from_path else next_pos
        if target is None:
            return False

        if not self.update_position(target, warehouse=warehouse, allow_goal=allow_goal):
            return False

        if from_path and self.path:
            self.path.popleft()
        self.total_active_time += 1
        self.ticks_elapsed += 1
        return True

    def step_along_path(self) -> Position:
        """Advance the robot one cell along its planned path (used by FleetController)."""
        if not self.path:
            raise RuntimeError(f"Robot {self.robot_id} has no remaining path to advance.")
        next_pos = self.path.popleft()
        if not self._is_orthogonal_step(self.position, next_pos):
            raise ValueError(
                f"Invalid non-orthogonal step from {self.position} to {next_pos}."
            )
        if self.status == RobotStatus.WAITING and self.resume_status is not None:
            self.status = self.resume_status
            self.resume_status = None
        self.consecutive_waits = 0
        self.position = next_pos
        self.distance_travelled += 1
        self.total_active_time += 1
        self.ticks_elapsed += 1
        return next_pos

    def collect_product(
        self,
        warehouse: Warehouse | None = None,
        product_id: str | None = None,
    ) -> bool:
        """Advance product collection by one discrete tick; return True when finished."""
        if self.status != RobotStatus.COLLECTING:
            self.status = RobotStatus.COLLECTING
            self.action_ticks_remaining = max(1, self.collection_ticks)

        self.action_ticks_remaining -= 1
        self.total_active_time += 1
        self.ticks_elapsed += 1

        if self.action_ticks_remaining <= 0:
            self.action_ticks_remaining = 0
            self.products_collected += 1
            if warehouse is not None and product_id is not None:
                warehouse.collect_product(product_id)
            return True
        return False

    def deliver_product(self) -> bool:
        """Advance delivery processing by one discrete tick; return True when finished."""
        if self.status != RobotStatus.DELIVERING:
            self.status = RobotStatus.DELIVERING
            self.action_ticks_remaining = max(1, self.delivery_ticks)

        self.action_ticks_remaining -= 1
        self.total_active_time += 1
        self.ticks_elapsed += 1

        if self.action_ticks_remaining <= 0:
            self.action_ticks_remaining = 0
            self.tasks_completed += 1
            self.status = RobotStatus.COMPLETED
            self.destination = None
            self.current_task_id = None
            self.path.clear()
            return True
        return False

    def update_status(self, new_status: RobotStatus) -> None:
        """Explicitly update the robot's operational status."""
        self.status = new_status

    def record_idle(self) -> None:
        """Increment idle tick counter when the robot has no active task."""
        self.status = RobotStatus.IDLE
        self.resume_status = None
        self.consecutive_waits = 0
        self.total_idle_time += 1
        self.ticks_elapsed += 1

    def record_wait(self) -> None:
        """Increment wait tick counter when blocked or waiting."""
        if self.status in (RobotStatus.MOVING_TO_PRODUCT, RobotStatus.MOVING_TO_PACKING):
            self.resume_status = self.status
        self.status = RobotStatus.WAITING
        self.wait_steps += 1
        self.consecutive_waits += 1
        self.total_active_time += 1
        self.ticks_elapsed += 1

    def reset(self, position: Position | None = None) -> None:
        """Reset the robot's state, path, and telemetry counters."""
        self.position = position if position is not None else self._initial_position
        self.destination = None
        self.path.clear()
        self.status = RobotStatus.IDLE
        self.resume_status = None
        self.current_task_id = None
        self.distance_travelled = 0
        self.tasks_completed = 0
        self.total_active_time = 0
        self.total_idle_time = 0
        self.wait_steps = 0
        self.consecutive_waits = 0
        self.products_collected = 0
        self.ticks_elapsed = 0
        self.action_ticks_remaining = 0
