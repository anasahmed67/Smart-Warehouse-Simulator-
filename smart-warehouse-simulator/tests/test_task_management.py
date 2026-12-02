"""Unit and integration tests for task management, product lifecycle, and simulation loop."""

from __future__ import annotations

import pytest

from algorithms.task_assignment import FirstAvailableTaskAssigner
from simulation.engine import SimulationConfig, SimulationEngine
from simulation.robot import Robot, RobotStatus
from simulation.task import Task, TaskManager, TaskStatus
from simulation.warehouse import PackingStation, Shelf, Warehouse


def _build_warehouse_with_products() -> Warehouse:
    warehouse = Warehouse(
        width=6,
        height=6,
        shelves=[
            Shelf(shelf_id="S-1", position=(1, 2)),
            Shelf(shelf_id="S-2", position=(3, 4)),
        ],
        packing_stations=[PackingStation(station_id="PS-1", position=(5, 5))],
        obstacles=[(2, 2)],
    )
    warehouse.place_product("P-1", (1, 2))
    warehouse.place_product("P-2", (3, 4))
    return warehouse


def test_task_creation_and_lifecycle_fields() -> None:
    warehouse = _build_warehouse_with_products()
    manager = TaskManager()

    task = manager.create_task(warehouse, product_id="P-1", created_step=2)
    assert task.task_id == "T-1"
    assert task.product_id == "P-1"
    assert task.product_location == (1, 2)
    assert task.packing_station_location == (5, 5)
    assert task.assigned_robot_id is None
    assert task.creation_time == 2
    assert task.start_time is None
    assert task.completion_time is None
    assert task.status == TaskStatus.PENDING
    assert task.total_delivery_duration is None

    task.assign("R-1", step=3)
    assert task.status == TaskStatus.ASSIGNED
    assert task.assigned_robot_id == "R-1"
    assert task.start_time == 3

    task.mark_picked_up(step=6)
    assert task.status == TaskStatus.IN_PROGRESS
    assert task.picked_up_step == 6

    task.mark_completed(step=12)
    assert task.status == TaskStatus.COMPLETED
    assert task.completion_time == 12
    assert task.total_delivery_duration == 9
    assert task.turnaround_steps == 10


def test_duplicate_task_and_double_collection_prevention() -> None:
    warehouse = _build_warehouse_with_products()
    manager = TaskManager()

    t1 = manager.create_task(warehouse, product_id="P-1", created_step=0)
    t2 = manager.create_task(warehouse, product_id="P-2", created_step=0)
    assert t1.task_id != t2.task_id

    # Same product cannot be assigned to multiple active tasks
    with pytest.raises(ValueError):
        manager.create_task(warehouse, product_id="P-1", created_step=1)

    # Duplicate task ID rejected
    with pytest.raises(ValueError):
        manager.register_task(
            Task(task_id=t1.task_id, pickup_pos=(1, 2), dropoff_pos=(5, 5)),
            warehouse=warehouse,
        )

    # Product cannot be collected twice
    warehouse.collect_product("P-1")
    with pytest.raises(ValueError):
        warehouse.collect_product("P-1")


def test_first_available_robot_assignment() -> None:
    r1 = Robot(robot_id="R-1", position=(0, 0))
    r2 = Robot(robot_id="R-2", position=(4, 4))
    t1 = Task(task_id="T-1", pickup_pos=(1, 2), dropoff_pos=(5, 5))
    t2 = Task(task_id="T-2", pickup_pos=(3, 4), dropoff_pos=(5, 5))

    assigner = FirstAvailableTaskAssigner()
    assignments = assigner.assign([r1, r2], [t1, t2])
    assert assignments == [(r1, t1), (r2, t2)]


def test_single_robot_completes_multiple_tasks_automatically() -> None:
    warehouse = _build_warehouse_with_products()
    config = SimulationConfig(
        num_robots=1,
        max_steps=60,
        task_arrival_rate=1.0,
        random_seed=42,
        auto_generate_tasks=True,
    )
    engine = SimulationEngine(warehouse=warehouse, config=config)
    engine.initialize_fleet()
    engine.run(steps=60)

    stats = engine.get_statistics()
    assert stats["total_tasks"] == 2
    assert stats["completed_tasks"] == 2
    assert stats["failed_tasks"] == 0
    assert stats["products_collected"] == 2
    assert stats["products_delivered"] == 2
    assert engine.robots[0].tasks_completed == 2
    assert engine.robots[0].products_collected == 2
    assert engine.robots[0].distance_travelled > 0
    assert all(p.collected and p.delivered for p in warehouse.products.values())


def test_failed_task_is_recorded_when_unreachable() -> None:
    warehouse = Warehouse(
        width=5,
        height=5,
        shelves=[Shelf(shelf_id="S-1", position=(0, 4))],
        packing_stations=[PackingStation(station_id="PS-1", position=(4, 4))],
    )
    warehouse.place_product("P-1", (0, 4))
    # Block (0, 4) from (0, 0) after placing the product
    warehouse.place_obstacle((0, 3))
    warehouse.place_obstacle((1, 4))

    engine = SimulationEngine(
        warehouse=warehouse,
        config=SimulationConfig(
            num_robots=1,
            max_steps=10,
            task_arrival_rate=0.0,
            random_seed=7,
            auto_generate_tasks=False,
        ),
    )
    engine.robots = [Robot(robot_id="R-1", position=(0, 0))]
    engine.generate_task()
    engine.run(steps=3)

    assert len(engine.task_manager.failed_tasks) == 1
    failed_task = engine.task_manager.failed_tasks[0]
    assert failed_task.status == TaskStatus.FAILED
    assert failed_task.failure_reason is not None
    assert engine.robots[0].status in (RobotStatus.IDLE, RobotStatus.COMPLETED)


def test_deterministic_task_generation_with_seed() -> None:
    w1 = _build_warehouse_with_products()
    w2 = _build_warehouse_with_products()

    cfg = SimulationConfig(num_robots=1, max_steps=30, task_arrival_rate=0.5, random_seed=123)
    e1 = SimulationEngine(warehouse=w1, config=cfg)
    e2 = SimulationEngine(warehouse=w2, config=cfg)
    e1.initialize_fleet()
    e2.initialize_fleet()

    e1.run(steps=30)
    e2.run(steps=30)

    seq1 = [(t.task_id, t.product_id, t.created_step, t.completed_step) for t in e1.tasks.values()]
    seq2 = [(t.task_id, t.product_id, t.created_step, t.completed_step) for t in e2.tasks.values()]
    assert seq1 == seq2
