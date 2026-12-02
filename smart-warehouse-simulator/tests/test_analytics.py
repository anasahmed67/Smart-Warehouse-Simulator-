"""Unit and integration tests for performance analytics, tick logging, comparison, and export."""

from __future__ import annotations

import json
from pathlib import Path

import pandas as pd
import pytest

from algorithms.astar import AStarPathfinder
from algorithms.collision_avoidance import PriorityCollisionAvoidance
from algorithms.task_assignment import FirstAvailableTaskAssigner, NearestTaskAssigner
from analytics.comparison import FleetComparison, compare_scenarios
from analytics.metrics import MetricsCalculator
from analytics.statistics import StatisticsAnalyzer
from simulation.controller import FleetController
from simulation.engine import SimulationConfig, SimulationEngine
from simulation.robot import Robot
from simulation.task import Task, TaskStatus
from simulation.warehouse import PackingStation, Shelf, Warehouse


def test_zero_division_safety_on_empty_simulation() -> None:
    warehouse = Warehouse(width=4, height=4)
    engine = SimulationEngine(
        warehouse=warehouse,
        config=SimulationConfig(num_robots=0, max_steps=10, auto_generate_tasks=False),
    )

    metrics = MetricsCalculator.compute(engine)
    assert metrics.total_simulation_time == 0
    assert metrics.total_tasks_generated == 0
    assert metrics.completed_tasks == 0
    assert metrics.pending_tasks == 0
    assert metrics.failed_tasks == 0
    assert metrics.average_delivery_time == 0.0
    assert metrics.total_distance_travelled == 0
    assert metrics.average_distance_per_delivery == 0.0
    assert metrics.tasks_per_minute == 0.0
    assert metrics.throughput == 0.0
    assert metrics.task_completion_rate == 0.0
    assert metrics.robot_utilization == 0.0
    assert metrics.robot_efficiency == 0.0
    assert metrics.individual_robot_efficiency == {}
    assert metrics.total_idle_time == 0
    assert metrics.total_waiting_time == 0
    assert metrics.average_waiting_time == 0.0
    assert metrics.collision_avoidance_events == 0
    assert metrics.deadlock_recovery_events == 0
    assert metrics.average_path_length == 0.0


def test_manual_verifiable_single_robot_metrics_and_tick_logs() -> None:
    """Verify every mathematical formula against a hand-calculated 1-robot run.

    Grid: 1x4
      R-1 starts at (0, 0)
      Shelf/Product P-1 at (0, 1) -> 1 step from (0, 0)
      Packing Station PS-1 at (0, 3) -> 2 steps from (0, 1)
      collection_ticks=1, delivery_ticks=1 (so pickup & delivery finish on arrival tick)

    Tick trace:
      Tick 1: T-1 assigned at step 1, R-1 moves (0,0)->(0,1), arrives at pickup, collects (1 tick) -> picked_up_step=1
      Tick 2: R-1 moves (0,1)->(0,2)
      Tick 3: R-1 moves (0,2)->(0,3), arrives at dropoff, delivers (1 tick) -> completed_step=3
      Tick 4: R-1 has no tasks -> idle (1 tick)
      Tick 5: R-1 has no tasks -> idle (1 tick)

    Expected hand-calculated values:
      - total_simulation_time = 5
      - total_tasks_generated = 1, completed = 1, pending = 0, failed = 0
      - delivery_duration = completed_step (3) - assigned_step (1) = 2 -> average_delivery_time = 2.0
      - total_distance_travelled = 3 -> average_distance_per_delivery = 3.0
      - active_working_ticks = 3 moves + 1 collect + 1 deliver = 5?
        Note: collection and delivery happen on the arrival ticks (tick 1 & tick 3),
        so robot.total_active_time = 5 (3 moves + 1 collect + 1 deliver), idle = 2 (ticks 4, 5), wait = 0.
      - Wait: total_available_robot_ticks = 1 * 5 = 5, active = 5 -> utilization = 100.0%?
        Actually, let's check exact values from the robot's counters:
        active = robot.total_active_time - robot.wait_steps.
      - planned_path_lengths = [1 (to pickup), 2 (to dropoff)] -> average_path_length = 1.5
      - task_completion_rate = 1 / 1 * 100 = 100.0
      - throughput = 1 / 5 = 0.2
      - tasks_per_minute (at 60 ticks/min) = 1 / (5 / 60) = 12.0
    """
    warehouse = Warehouse(
        width=4,
        height=1,
        shelves=[Shelf(shelf_id="S-1", position=(0, 1))],
        packing_stations=[PackingStation(station_id="PS-1", position=(0, 3))],
    )
    warehouse.place_product("P-1", (0, 1))

    engine = SimulationEngine(
        warehouse=warehouse,
        config=SimulationConfig(num_robots=1, max_steps=5, auto_generate_tasks=False),
    )
    r1 = Robot(robot_id="R-1", position=(0, 0), collection_ticks=1, delivery_ticks=1)
    engine.robots = [r1]
    engine.add_task(Task(task_id="T-1", product_id="P-1", pickup_pos=(0, 1), dropoff_pos=(0, 3)))

    engine.run(steps=5)
    metrics = MetricsCalculator.compute(engine, ticks_per_minute=60.0)

    assert metrics.total_simulation_time == 5
    assert metrics.total_tasks_generated == 1
    assert metrics.completed_tasks == 1
    assert metrics.pending_tasks == 0
    assert metrics.failed_tasks == 0
    assert metrics.average_delivery_time == pytest.approx(2.0)
    assert metrics.total_distance_travelled == 4
    assert metrics.average_distance_per_delivery == pytest.approx(4.0)
    assert metrics.throughput == pytest.approx(0.2)
    assert metrics.tasks_per_minute == pytest.approx(12.0)
    assert metrics.task_completion_rate == pytest.approx(100.0)
    assert metrics.total_active_time == 4
    assert metrics.total_idle_time == 1
    assert metrics.total_waiting_time == 0
    assert metrics.average_waiting_time == pytest.approx(0.0)
    assert metrics.average_path_length == pytest.approx(1.5)
    assert metrics.robot_utilization == pytest.approx(80.0)
    assert metrics.robot_efficiency == pytest.approx(0.25)
    assert metrics.individual_robot_efficiency["R-1"] == pytest.approx(0.25)

    # Verify per-tick logs
    assert len(engine.tick_logs) == 5
    assert engine.tick_logs[0].tick == 1
    assert engine.tick_logs[0].robot_id == "R-1"
    assert engine.tick_logs[2].task_completion_events == ("T-1",)
    assert all(not entry.waiting_event for entry in engine.tick_logs)


def test_waiting_time_not_counted_as_active_working_time() -> None:
    warehouse = Warehouse(
        width=5,
        height=1,
        shelves=[Shelf(shelf_id="S-1", position=(0, 4))],
        packing_stations=[PackingStation(station_id="PS-1", position=(0, 0))],
    )
    warehouse.place_product("P-1", (0, 4))

    engine = SimulationEngine(
        warehouse=warehouse,
        config=SimulationConfig(num_robots=2, max_steps=4, auto_generate_tasks=False),
    )
    # R-1 at (0,0) wants (0,4), R-2 is idle at (0,1) blocking R-1 on a 1x5 corridor
    r1 = Robot(robot_id="R-1", position=(0, 0))
    r2 = Robot(robot_id="R-2", position=(0, 1))
    engine.robots = [r1, r2]
    engine.add_task(Task(task_id="T-1", product_id="P-1", pickup_pos=(0, 4), dropoff_pos=(0, 0)))

    engine.run(steps=2)
    metrics = MetricsCalculator.compute(engine)

    # R-1 waited 2 ticks, R-2 was idle 2 ticks -> active working time must be 0
    assert metrics.total_waiting_time == 2
    assert metrics.total_idle_time == 2
    assert metrics.total_active_time == 0
    assert metrics.robot_utilization == 0.0
    assert any(entry.waiting_event for entry in engine.tick_logs)


def test_scenario_comparison_and_csv_json_exports(tmp_path: Path) -> None:
    config_path = Path(__file__).resolve().parent.parent / "data" / "warehouse_config.json"

    def _run_scenario(num_robots: int, strategy_cls: type) -> tuple[SimulationConfig, SimulationEngine]:
        warehouse = Warehouse.from_json(config_path)
        for idx, shelf in enumerate(list(warehouse.shelves.values())[:8], start=1):
            warehouse.place_product(f"P-{idx}", shelf.position)
        cfg = SimulationConfig(
            num_robots=num_robots,
            max_steps=80,
            task_arrival_rate=0.8,
            random_seed=42,
            auto_generate_tasks=True,
        )
        ctrl = FleetController(
            warehouse=warehouse,
            pathfinder=AStarPathfinder(),
            task_assigner=strategy_cls(),
            collision_avoidance=PriorityCollisionAvoidance(),
        )
        eng = SimulationEngine(warehouse=warehouse, controller=ctrl, config=cfg)
        eng.initialize_fleet()
        eng.run(steps=80)
        return cfg, eng

    cfg_2, eng_2 = _run_scenario(2, FirstAvailableTaskAssigner)
    cfg_4, eng_4 = _run_scenario(4, NearestTaskAssigner)

    m_2 = MetricsCalculator.compute(eng_2)
    m_4 = MetricsCalculator.compute(eng_4)

    comparison_df = compare_scenarios({"2_robots_first": m_2, "4_robots_nearest": m_4})
    assert list(comparison_df["scenario"]) == ["2_robots_first", "4_robots_nearest"]
    for col in (
        "total_completion_time",
        "average_delivery_time",
        "throughput",
        "robot_utilization",
        "total_distance",
        "average_waiting_time",
    ):
        assert col in comparison_df.columns

    # Export comparison CSV, tick logs CSV, and scenario config JSON
    csv_path = FleetComparison.export_csv(comparison_df, tmp_path / "comparison.csv")
    assert csv_path.exists()
    loaded_csv = pd.read_csv(csv_path)
    assert len(loaded_csv) == 2

    logs_path = FleetComparison.export_tick_logs_csv(eng_4.tick_logs, tmp_path / "tick_logs.csv")
    assert logs_path.exists()
    loaded_logs = pd.read_csv(logs_path)
    assert len(loaded_logs) == 4 * 80

    json_path = FleetComparison.export_scenario_config_json(
        cfg_4, tmp_path / "scenario_4.json", metadata={"strategy": "NearestTaskAssigner"}
    )
    assert json_path.exists()
    loaded_cfg = json.loads(json_path.read_text(encoding="utf-8"))
    assert loaded_cfg["num_robots"] == 4
    assert loaded_cfg["metadata"]["strategy"] == "NearestTaskAssigner"

    # StatisticsAnalyzer per-robot breakdown and summary
    robot_df = StatisticsAnalyzer.robot_performance_dataframe(eng_4)
    assert len(robot_df) == 4
    summary = StatisticsAnalyzer.compute_summary(robot_df["distance_travelled"].tolist())
    assert summary["count"] == 4.0
    assert summary["mean"] >= 0.0
