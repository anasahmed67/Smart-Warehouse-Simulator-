"""Comprehensive QA audit tests covering critical simulation scenarios, validation rules, and bug fixes."""

from __future__ import annotations

from pathlib import Path

import pytest
from streamlit.testing.v1 import AppTest

from algorithms.astar import AStarPathfinder
from algorithms.bfs import BFSPathfinder
from algorithms.collision_avoidance import PriorityCollisionAvoidance
from algorithms.task_assignment import FirstAvailableTaskAssigner, NearestTaskAssigner
from analytics.comparison import FleetComparison
from analytics.metrics import MetricsCalculator
from simulation.controller import FleetController
from simulation.engine import SimulationConfig, SimulationEngine
from simulation.robot import Robot, RobotStatus
from simulation.task import Task, TaskStatus
from simulation.warehouse import CellType, PackingStation, Shelf, Warehouse
from visualization.dashboard import _is_simulation_complete

APP_PATH = str(Path(__file__).resolve().parent.parent / "app.py")


def assert_all_validation_rules(engine: SimulationEngine) -> None:
    """Enforce all 10 QA validation rules on an executed SimulationEngine."""
    warehouse = engine.warehouse

    # Rule 5 & Rule 2 & Rule 1: Check every recorded tick snapshot
    for snap in engine.history:
        positions = list(snap.robot_positions.values())
        # Rule 2: No two robots can occupy the same cell
        assert len(positions) == len(set(positions)), (
            f"Rule 2 violated at step {snap.step}: {snap.robot_positions}"
        )
        for rid, pos in snap.robot_positions.items():
            # Rule 5: No robot can move outside warehouse boundaries
            assert warehouse.is_within_bounds(pos), (
                f"Rule 5 violated at step {snap.step}: {rid} at {pos}"
            )
            # Rule 1: No robot can occupy an obstacle or non-goal shelf
            cell = warehouse.get_cell(pos)
            assert cell.cell_type != CellType.OBSTACLE, (
                f"Rule 1/obstacle violated at step {snap.step}: {rid} at {pos}"
            )

    # Rule 1 (current robot positions): idle robots must not occupy shelves
    for robot in engine.robots:
        assert warehouse.is_within_bounds(robot.position)
        if robot.status == RobotStatus.IDLE:
            assert warehouse.get_cell(robot.position).cell_type not in (
                CellType.SHELF,
                CellType.PRODUCT,
                CellType.OBSTACLE,
            ), f"Rule 1 violated: idle robot {robot.robot_id} at shelf/obstacle {robot.position}"

    # Rule 3 & Rule 4: No product collected twice / no task delivered twice
    collected_products = [p for p in warehouse.products.values() if p.collected]
    delivered_products = [p for p in warehouse.products.values() if p.delivered]
    completed_tasks = [t for t in engine.tasks.values() if t.status == TaskStatus.COMPLETED]
    assert len(delivered_products) <= len(collected_products)

    completed_product_ids = [t.product_id for t in completed_tasks if t.product_id is not None]
    assert len(completed_product_ids) == len(set(completed_product_ids)), (
        "Rule 3/4 violated: duplicate product completion"
    )

    # Rule 6: Every completed task must have a valid delivery time
    for task in completed_tasks:
        assert task.completed_step is not None
        assert task.assigned_step is not None
        assert task.picked_up_step is not None
        assert task.assigned_step <= task.picked_up_step <= task.completed_step
        assert task.total_delivery_duration is not None
        assert task.total_delivery_duration >= 0

    # Rule 7: Distance travelled must match actual movements in tick_logs
    if engine.tick_logs:
        last_dist: dict[str, int] = {}
        last_pos: dict[str, tuple[int, int]] = {}
        for entry in engine.tick_logs:
            if entry.robot_id in last_dist:
                assert entry.distance_travelled >= last_dist[entry.robot_id]
                if entry.position != last_pos[entry.robot_id]:
                    assert entry.distance_travelled >= last_dist[entry.robot_id] + 1
            last_dist[entry.robot_id] = entry.distance_travelled
            last_pos[entry.robot_id] = entry.position

    # Rule 8: Simulation time must advance consistently
    expected_steps = list(range(1, engine.current_step + 1))
    assert [s.step for s in engine.history] == expected_steps

    # Rule 9 & Rule 10: Utilization <= 100% and task completion stats match
    metrics = MetricsCalculator.compute(engine)
    assert 0.0 <= metrics.robot_utilization <= 100.0
    assert metrics.completed_tasks == len(completed_tasks)
    stats = engine.get_statistics()
    assert stats["completed_tasks"] == len(completed_tasks)


def test_one_robot_collecting_multiple_products() -> None:
    warehouse = Warehouse.generate_random(width=10, height=10, num_shelves=12, num_products=5, seed=10)
    engine = SimulationEngine(
        warehouse=warehouse,
        config=SimulationConfig(num_robots=1, max_steps=200, task_arrival_rate=1.0, random_seed=10),
    )
    engine.initialize_fleet()
    engine.run(steps=200)
    assert_all_validation_rules(engine)
    assert engine.get_statistics()["completed_tasks"] == 5
    assert engine.robots[0].products_collected == 5


def test_two_robots_collecting_different_products() -> None:
    warehouse = Warehouse.generate_random(width=12, height=12, num_shelves=15, num_products=6, seed=21)
    engine = SimulationEngine(
        warehouse=warehouse,
        config=SimulationConfig(num_robots=2, max_steps=150, task_arrival_rate=1.0, random_seed=21),
    )
    engine.initialize_fleet()
    engine.run(steps=150)
    assert_all_validation_rules(engine)
    assert engine.get_statistics()["completed_tasks"] == 6


def test_five_robots_working_simultaneously() -> None:
    warehouse = Warehouse.generate_random(width=15, height=15, num_shelves=25, num_products=15, seed=33)
    engine = SimulationEngine(
        warehouse=warehouse,
        config=SimulationConfig(num_robots=5, max_steps=250, task_arrival_rate=1.0, random_seed=33),
    )
    engine.initialize_fleet()
    engine.run(steps=250)
    assert_all_validation_rules(engine)
    assert engine.get_statistics()["completed_tasks"] == 15


def test_multiple_robots_requesting_same_location() -> None:
    warehouse = Warehouse(
        width=5,
        height=5,
        packing_stations=[PackingStation("PS-1", (4, 4))],
    )
    r1 = Robot("R-1", (1, 2), status=RobotStatus.MOVING_TO_PRODUCT, destination=(2, 2))
    r2 = Robot("R-2", (2, 1), status=RobotStatus.MOVING_TO_PRODUCT, destination=(2, 2))
    r3 = Robot("R-3", (2, 3), status=RobotStatus.MOVING_TO_PRODUCT, destination=(2, 2))
    r4 = Robot("R-4", (3, 2), status=RobotStatus.MOVING_TO_PRODUCT, destination=(2, 2))
    for r in (r1, r2, r3, r4):
        r.set_path([(2, 2)])
    resolver = PriorityCollisionAvoidance()
    approved, conflicts = resolver.resolve(
        [r1, r2, r3, r4],
        {r.robot_id: (2, 2) for r in (r1, r2, r3, r4)},
    )
    assert len(set(approved.values())) == 4
    assert conflicts == 3


def test_robots_encountering_and_blocked_by_other_robots() -> None:
    warehouse = Warehouse(
        width=6,
        height=3,
        shelves=[Shelf("S-1", (1, 5)), Shelf("S-2", (1, 0))],
        packing_stations=[PackingStation("PS-1", (2, 3))],
    )
    warehouse.place_product("P-1", (1, 5))
    warehouse.place_product("P-2", (1, 0))
    engine = SimulationEngine(
        warehouse=warehouse,
        config=SimulationConfig(num_robots=2, max_steps=50, auto_generate_tasks=False, deadlock_wait_threshold=2),
    )
    engine.robots = [Robot("R-1", (1, 1)), Robot("R-2", (1, 4))]
    engine.add_task(Task("T-1", product_id="P-1", pickup_pos=(1, 5), dropoff_pos=(2, 3)))
    engine.add_task(Task("T-2", product_id="P-2", pickup_pos=(1, 0), dropoff_pos=(2, 3)))
    engine.run(steps=50)
    assert_all_validation_rules(engine)
    assert engine.get_statistics()["completed_tasks"] == 2


def test_unreachable_product_with_auto_generate_does_not_loop_failures() -> None:
    warehouse = Warehouse(
        width=5,
        height=5,
        shelves=[Shelf("S-1", (0, 4))],
        packing_stations=[PackingStation("PS-1", (4, 4))],
    )
    warehouse.place_product("P-1", (0, 4))
    # Seal off (0, 4) after product placement
    warehouse.place_obstacle((0, 3))
    warehouse.place_obstacle((1, 4))

    engine = SimulationEngine(
        warehouse=warehouse,
        config=SimulationConfig(num_robots=1, max_steps=20, task_arrival_rate=1.0, auto_generate_tasks=True),
    )
    engine.robots = [Robot("R-1", (0, 0))]
    engine.run(steps=20)

    assert_all_validation_rules(engine)
    # Must fail once and NOT create 20 duplicate failed tasks
    assert len(engine.task_manager.failed_tasks) == 1
    assert len(engine.tasks) == 1
    assert _is_simulation_complete(engine) is True


def test_no_pending_tasks_and_all_tasks_completed() -> None:
    warehouse = Warehouse.generate_random(width=8, height=8, num_shelves=6, num_products=2, seed=5)
    engine = SimulationEngine(
        warehouse=warehouse,
        config=SimulationConfig(num_robots=2, max_steps=30, auto_generate_tasks=False),
    )
    engine.initialize_fleet()
    engine.run(steps=15)
    assert_all_validation_rules(engine)
    metrics = MetricsCalculator.compute(engine)
    assert metrics.total_tasks_generated == 0
    assert metrics.robot_utilization == 0.0
    assert metrics.total_idle_time == 30


def test_no_available_robots() -> None:
    warehouse = Warehouse(
        width=5,
        height=5,
        shelves=[Shelf("S-1", (0, 4)), Shelf("S-2", (4, 0))],
        packing_stations=[PackingStation("PS-1", (2, 2))],
    )
    warehouse.place_product("P-1", (0, 4))
    warehouse.place_product("P-2", (4, 0))
    engine = SimulationEngine(
        warehouse=warehouse,
        config=SimulationConfig(num_robots=0, max_steps=10, task_arrival_rate=1.0, auto_generate_tasks=True),
    )
    engine.initialize_fleet()
    engine.run(steps=10)
    assert_all_validation_rules(engine)
    assert len(engine.robots) == 0
    assert engine.get_statistics()["completed_tasks"] == 0


@pytest.mark.parametrize("size", [(8, 8), (15, 15), (25, 25)])
@pytest.mark.parametrize("num_products", [1, 5, 12])
def test_different_warehouse_sizes_and_product_counts(
    size: tuple[int, int], num_products: int
) -> None:
    w, h = size
    warehouse = Warehouse.generate_random(
        width=w, height=h, num_shelves=max(num_products, 15), num_products=num_products, seed=42
    )
    engine = SimulationEngine(
        warehouse=warehouse,
        config=SimulationConfig(num_robots=3, max_steps=350, task_arrival_rate=1.0, random_seed=42),
    )
    engine.initialize_fleet()
    engine.run(steps=350)
    assert_all_validation_rules(engine)
    assert engine.get_statistics()["completed_tasks"] == num_products


def test_warehouse_reset_keep_layout_resets_delivered_flag() -> None:
    warehouse = Warehouse(
        width=5,
        height=5,
        shelves=[Shelf("S-1", (0, 4))],
        packing_stations=[PackingStation("PS-1", (4, 4))],
    )
    warehouse.place_product("P-1", (0, 4))
    warehouse.collect_product("P-1")
    warehouse.deliver_product("P-1")
    assert warehouse.products["P-1"].delivered is True

    warehouse.reset(keep_layout=True)
    assert warehouse.products["P-1"].collected is False
    assert warehouse.products["P-1"].delivered is False
    assert warehouse.products["P-1"].assigned_task_id is None
    assert warehouse.grid[0, 4] == CellType.PRODUCT


def test_waiting_carrying_robot_retains_priority() -> None:
    r1 = Robot("R-1", (0, 0), status=RobotStatus.MOVING_TO_PRODUCT, consecutive_waits=1)
    r2 = Robot("R-2", (0, 2), status=RobotStatus.MOVING_TO_PACKING, consecutive_waits=0)
    r2.record_wait()  # now WAITING with resume_status=MOVING_TO_PACKING, consecutive_waits=1

    resolver = PriorityCollisionAvoidance()
    approved, _ = resolver.resolve([r1, r2], {"R-1": (0, 1), "R-2": (0, 1)})
    assert approved["R-2"] == (0, 1)
    assert approved["R-1"] == (0, 0)


def test_csv_export_and_empty_robot_monitoring_dashboard(tmp_path: Path) -> None:
    warehouse = Warehouse(width=6, height=6)
    engine = SimulationEngine(
        warehouse=warehouse,
        config=SimulationConfig(num_robots=0, max_steps=5, auto_generate_tasks=False),
    )
    engine.run(steps=5)
    csv_path = FleetComparison.export_tick_logs_csv(engine.tick_logs, tmp_path / "empty_logs.csv")
    assert csv_path.exists()

    at = AppTest.from_file(APP_PATH, default_timeout=15)
    at.run()
    at.session_state["sim_engine"] = engine
    at.sidebar.radio[0].set_value("Robot Monitoring").run()
    assert not at.exception


def test_demo_scenario_and_quick_comparison_in_dashboard() -> None:
    at = AppTest.from_file(APP_PATH, default_timeout=30)
    at.run()
    assert not at.exception

    # Load Demo Scenario
    load_demo_btn = next(b for b in at.button if b.label == "Load Demo Scenario")
    load_demo_btn.click().run()
    assert not at.exception
    engine = at.session_state["sim_engine"]
    assert engine.warehouse.width == 15
    assert engine.warehouse.height == 15
    assert len(engine.warehouse.shelves) == 25
    assert len(engine.tasks) == 30
    assert len(engine.robots) == 3
    assert at.session_state["sim_status"] == "idle"

    # Run Demo Scenario to completion
    run_all_btn = next(b for b in at.button if b.label == "Run Until Completion")
    run_all_btn.click().run()
    assert not at.exception
    assert at.session_state["sim_status"] == "completed"
    engine = at.session_state["sim_engine"]
    assert_all_validation_rules(engine)
    assert engine.get_statistics()["completed_tasks"] == 30

    # Run Quick Comparison (1 vs 3 vs 5 Robots)
    comp_btn = next(b for b in at.button if b.label == "Quick Comparison (1 vs 3 vs 5 Robots)")
    comp_btn.click().run()
    assert not at.exception
    demo_df = at.session_state["demo_comparison"]
    assert demo_df is not None
    assert list(demo_df["Robots"]) == [1, 3, 5]
    assert list(demo_df["Completed Tasks"]) == [30, 30, 30]


def test_waiting_robot_already_at_destination_resumes_and_completes() -> None:
    """A waiting robot positioned at its destination must resume and complete delivery."""
    warehouse = Warehouse(
        width=4,
        height=4,
        shelves=[Shelf("S-1", (0, 1))],
        packing_stations=[PackingStation("PS-1", (2, 2))],
    )
    warehouse.place_product("P-1", (0, 1))
    warehouse.collect_product("P-1")

    robot = Robot(
        robot_id="R-1",
        position=(2, 2),
        destination=(2, 2),
        status=RobotStatus.WAITING,
        resume_status=RobotStatus.MOVING_TO_PACKING,
        current_task_id="T-1",
        delivery_ticks=1,
    )
    task = Task(
        task_id="T-1",
        shelf_id="S-1",
        pickup_pos=(0, 1),
        dropoff_pos=(2, 2),
        product_id="P-1",
        assigned_robot_id="R-1",
        assigned_step=1,
        picked_up_step=2,
        status=TaskStatus.IN_PROGRESS,
    )
    engine = SimulationEngine(
        warehouse=warehouse,
        config=SimulationConfig(num_robots=1, max_steps=5, auto_generate_tasks=False),
    )
    engine.robots = [robot]
    engine.tasks = {"T-1": task}
    engine.task_manager.tasks = engine.tasks

    engine.step()
    assert task.status == TaskStatus.COMPLETED
    assert robot.status == RobotStatus.COMPLETED
    assert warehouse.products["P-1"].delivered is True


def test_warehouse_preserves_delivered_flag_on_init() -> None:
    """Warehouse initialization preserves both collected and delivered flags on products."""
    from simulation.warehouse import Product

    warehouse = Warehouse(
        width=5,
        height=5,
        shelves=[Shelf("S-1", (1, 1))],
        packing_stations=[PackingStation("PS-1", (4, 4))],
        products=[Product("P-1", (1, 1), collected=True, delivered=True)],
    )
    assert warehouse.products["P-1"].collected is True
    assert warehouse.products["P-1"].delivered is True


@pytest.mark.parametrize(
    "module_name",
    ["app", "simulation", "algorithms", "analytics", "experiments", "visualization"],
)
def test_package_imports_cleanly_in_isolation(module_name: str) -> None:
    """Every top-level package and app.py must import without circular import errors."""
    import subprocess
    import sys

    project_root = Path(__file__).resolve().parent.parent
    result = subprocess.run(
        [sys.executable, "-c", f"import {module_name}"],
        cwd=str(project_root),
        capture_output=True,
        text=True,
        check=False,
    )
    assert result.returncode == 0, f"Importing {module_name} failed:\n{result.stderr}"



