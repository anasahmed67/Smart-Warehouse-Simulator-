"""Order and pick-and-deliver task lifecycle models and task management."""

from __future__ import annotations

import random
from dataclasses import dataclass, field
from enum import Enum

from simulation.warehouse import Position, Warehouse


class TaskStatus(str, Enum):
    """Lifecycle states for a warehouse fulfillment task."""

    PENDING = "pending"
    ASSIGNED = "assigned"
    IN_PROGRESS = "in_progress"
    COMPLETED = "completed"
    FAILED = "failed"


@dataclass
class Task:
    """Represents a single item pickup from a shelf and delivery to a packing station."""

    task_id: str
    shelf_id: str | None = None
    pickup_pos: Position = (0, 0)
    dropoff_pos: Position = (0, 0)
    product_id: str | None = None
    created_step: int = 0
    assigned_step: int | None = None
    picked_up_step: int | None = None
    completed_step: int | None = None
    assigned_robot_id: str | None = None
    status: TaskStatus = TaskStatus.PENDING
    failure_reason: str | None = None

    @property
    def product_location(self) -> Position:
        """Alias for `pickup_pos`."""
        return self.pickup_pos

    @property
    def packing_station_location(self) -> Position:
        """Alias for `dropoff_pos`."""
        return self.dropoff_pos

    @property
    def creation_time(self) -> int:
        """Simulation tick when the task was created."""
        return self.created_step

    @property
    def start_time(self) -> int | None:
        """Simulation tick when the task was assigned/started."""
        return self.assigned_step

    @property
    def completion_time(self) -> int | None:
        """Simulation tick when the task finished (completed or failed)."""
        return self.completed_step

    def assign(self, robot_id: str, step: int) -> None:
        """Assign this task to a robot at the given simulation step."""
        if self.status != TaskStatus.PENDING:
            raise ValueError(f"Cannot assign task {self.task_id} in state {self.status}.")
        self.assigned_robot_id = robot_id
        self.assigned_step = step
        self.status = TaskStatus.ASSIGNED

    def mark_picked_up(self, step: int) -> None:
        """Record that the robot has collected the item from the shelf."""
        if self.status != TaskStatus.ASSIGNED:
            raise ValueError(f"Cannot pick up task {self.task_id} in state {self.status}.")
        self.picked_up_step = step
        self.status = TaskStatus.IN_PROGRESS

    def mark_completed(self, step: int) -> None:
        """Record that the item was delivered to the packing station."""
        if self.status != TaskStatus.IN_PROGRESS:
            raise ValueError(f"Cannot complete task {self.task_id} in state {self.status}.")
        self.completed_step = step
        self.status = TaskStatus.COMPLETED

    def mark_failed(self, step: int, reason: str | None = None) -> None:
        """Record that the task failed and cannot be completed."""
        if self.status == TaskStatus.COMPLETED:
            raise ValueError(f"Cannot fail already completed task {self.task_id}.")
        self.completed_step = step
        self.status = TaskStatus.FAILED
        self.failure_reason = reason

    @property
    def turnaround_steps(self) -> int | None:
        """Total steps from task creation to completion, or None if incomplete."""
        if self.completed_step is None:
            return None
        return self.completed_step - self.created_step

    @property
    def total_delivery_duration(self) -> int | None:
        """Total steps from task start (or creation) to completion."""
        if self.completed_step is None or self.status != TaskStatus.COMPLETED:
            return None
        start = self.assigned_step if self.assigned_step is not None else self.created_step
        return self.completed_step - start


@dataclass
class TaskManager:
    """Manages task creation, duplicate product prevention, and failed task tracking."""

    tasks: dict[str, Task] = field(default_factory=dict)
    failed_tasks: list[Task] = field(default_factory=list)
    _next_id: int = 1

    def next_task_id(self) -> str:
        """Generate a guaranteed unique task ID."""
        while True:
            candidate = f"T-{self._next_id}"
            self._next_id += 1
            if candidate not in self.tasks:
                return candidate

    def has_active_task_for_product(self, product_id: str) -> bool:
        """Return True if `product_id` already has a pending, assigned, or in-progress task."""
        return any(
            t.product_id == product_id
            and t.status in (TaskStatus.PENDING, TaskStatus.ASSIGNED, TaskStatus.IN_PROGRESS)
            for t in self.tasks.values()
        )

    def create_task(
        self,
        warehouse: Warehouse,
        product_id: str,
        dropoff_pos: Position | None = None,
        created_step: int = 0,
        task_id: str | None = None,
    ) -> Task:
        """Create and register a collection task for `product_id`."""
        if product_id not in warehouse.products:
            raise ValueError(f"Unknown product_id: {product_id}")

        product = warehouse.products[product_id]
        if product.collected:
            raise ValueError(f"Product {product_id} has already been collected.")
        if product.delivered:
            raise ValueError(f"Product {product_id} has already been delivered.")
        if product.assigned_task_id is not None or self.has_active_task_for_product(product_id):
            raise ValueError(f"Product {product_id} is already assigned to an active task.")

        if dropoff_pos is None:
            if not warehouse.packing_stations:
                raise ValueError("Warehouse has no packing stations.")
            dropoff_pos = next(iter(warehouse.packing_stations.values())).position

        resolved_id = task_id if task_id is not None else self.next_task_id()
        if resolved_id in self.tasks:
            raise ValueError(f"Duplicate task_id: {resolved_id}")

        cell = warehouse.get_cell(product.shelf_location)
        task = Task(
            task_id=resolved_id,
            shelf_id=cell.shelf_id,
            pickup_pos=product.shelf_location,
            dropoff_pos=dropoff_pos,
            product_id=product_id,
            created_step=created_step,
        )
        self.tasks[resolved_id] = task
        product.assigned_task_id = resolved_id
        return task

    def register_task(self, task: Task, warehouse: Warehouse | None = None) -> None:
        """Register an externally constructed task while enforcing uniqueness and product rules."""
        if task.task_id in self.tasks:
            raise ValueError(f"Duplicate task_id: {task.task_id}")
        if task.product_id is not None:
            if self.has_active_task_for_product(task.product_id):
                raise ValueError(f"Product {task.product_id} already has an active task.")
            if warehouse is not None and task.product_id in warehouse.products:
                product = warehouse.products[task.product_id]
                if product.collected or product.delivered:
                    raise ValueError(f"Product {task.product_id} is already collected/delivered.")
                product.assigned_task_id = task.task_id
        self.tasks[task.task_id] = task

    def generate_task(
        self,
        warehouse: Warehouse,
        step: int,
        rng: random.Random | None = None,
    ) -> Task | None:
        """Deterministically or sequentially generate a task for an eligible product."""
        if not warehouse.packing_stations:
            return None

        eligible_products = [
            p
            for p in warehouse.products.values()
            if not p.collected
            and not p.delivered
            and p.assigned_task_id is None
            and not self.has_active_task_for_product(p.product_id)
        ]
        if not eligible_products:
            return None

        stations = list(warehouse.packing_stations.values())
        product = rng.choice(eligible_products) if rng is not None else eligible_products[0]
        station = rng.choice(stations) if rng is not None else stations[0]
        return self.create_task(
            warehouse=warehouse,
            product_id=product.product_id,
            dropoff_pos=station.position,
            created_step=step,
        )

    def record_failure(self, task: Task, warehouse: Warehouse | None = None) -> None:
        """Record a failed task without releasing product reservation to prevent retry loops."""
        if task not in self.failed_tasks:
            self.failed_tasks.append(task)

    def get_pending_tasks(self) -> list[Task]:
        """Return all tasks currently in PENDING state."""
        return [t for t in self.tasks.values() if t.status == TaskStatus.PENDING]
