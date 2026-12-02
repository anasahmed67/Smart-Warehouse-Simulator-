"""Tests for the four-page Streamlit dashboard, controls, and charts."""

from __future__ import annotations

from pathlib import Path

from streamlit.testing.v1 import AppTest

from analytics.statistics import StatisticsAnalyzer
from simulation.engine import SimulationEngine
from visualization.charts import ChartBuilder
from visualization.dashboard import DashboardApp, _build_robot_table

APP_PATH = str(Path(__file__).resolve().parent.parent / "app.py")


def test_dashboard_initial_load_and_session_persistence() -> None:
    """Dashboard loads cleanly and preserves the same engine instance across reruns."""
    at = AppTest.from_file(APP_PATH, default_timeout=15)
    at.run()
    assert not at.exception
    assert "sim_engine" in at.session_state
    engine_before = at.session_state["sim_engine"]
    assert isinstance(engine_before, SimulationEngine)
    assert at.session_state["sim_status"] == "idle"

    # Triggering a simple rerun without Generate/Reset must not recreate the engine.
    at.run()
    assert not at.exception
    assert at.session_state["sim_engine"] is engine_before


def test_dashboard_controls_start_pause_resume_reset_and_complete() -> None:
    """Every control button updates simulation status and engine state accurately."""
    at = AppTest.from_file(APP_PATH, default_timeout=20)
    at.run()
    assert not at.exception

    # Start Simulation
    start_btn = next(b for b in at.button if b.label == "Start Simulation")
    start_btn.click().run()
    assert not at.exception
    assert at.session_state["sim_status"] == "running"
    assert at.session_state["sim_engine"].current_step >= 1

    # Pause Simulation
    pause_btn = next(b for b in at.button if b.label == "Pause Simulation")
    pause_btn.click().run()
    assert not at.exception
    assert at.session_state["sim_status"] == "paused"
    paused_step = at.session_state["sim_engine"].current_step

    # Resume Simulation
    resume_btn = next(b for b in at.button if b.label == "Resume Simulation")
    resume_btn.click().run()
    assert not at.exception
    assert at.session_state["sim_status"] == "running"
    assert at.session_state["sim_engine"].current_step >= paused_step

    # Reset Simulation
    reset_btn = next(b for b in at.button if b.label == "Reset Simulation")
    reset_btn.click().run()
    assert not at.exception
    assert at.session_state["sim_status"] == "idle"
    assert at.session_state["sim_engine"].current_step == 0

    # Run Until Completion
    run_all_btn = next(b for b in at.button if b.label == "Run Until Completion")
    run_all_btn.click().run()
    assert not at.exception
    assert at.session_state["sim_status"] == "completed"
    engine = at.session_state["sim_engine"]
    assert engine.current_step > 0
    assert any(t.status.value == "completed" for t in engine.tasks.values())


def test_dashboard_generate_warehouse_and_all_pages() -> None:
    """Generate Warehouse updates parameters and all 4 pages render without errors."""
    at = AppTest.from_file(APP_PATH, default_timeout=20)
    at.run()
    assert not at.exception

    # Change sidebar sliders and click Generate Warehouse
    at.sidebar.slider[0].set_value(12)  # width
    at.sidebar.slider[1].set_value(12)  # height
    at.sidebar.slider[4].set_value(4)   # num_robots
    gen_btn = next(b for b in at.button if b.label == "Generate Warehouse")
    gen_btn.click().run()
    assert not at.exception
    engine = at.session_state["sim_engine"]
    assert engine.warehouse.width == 12
    assert engine.warehouse.height == 12
    assert len(engine.robots) == 4

    # Run until completion so analytics, comparison, and monitoring have real data
    run_all_btn = next(b for b in at.button if b.label == "Run Until Completion")
    run_all_btn.click().run()
    assert not at.exception

    # Page 2: Performance Analytics
    at.sidebar.radio[0].set_value("Performance Analytics").run()
    assert not at.exception

    # Page 3: Scenario Comparison (save 2 scenarios and compare)
    at.sidebar.radio[0].set_value("Scenario Comparison").run()
    assert not at.exception
    save_btn = next(b for b in at.button if b.label == "Save Current Scenario")
    save_btn.click().run()
    assert not at.exception
    assert len(at.session_state["saved_scenarios"]) == 1

    # Save a second scenario with a distinct name
    at.text_input[0].set_value("Baseline A*")
    save_btn = next(b for b in at.button if b.label == "Save Current Scenario")
    save_btn.click().run()
    assert not at.exception
    assert len(at.session_state["saved_scenarios"]) == 2

    # Page 4: Robot Monitoring
    at.sidebar.radio[0].set_value("Robot Monitoring").run()
    assert not at.exception
    assert len(at.selectbox) >= 1


def test_chart_builders_with_real_simulation_data() -> None:
    """All ChartBuilder figures build cleanly for both empty and executed simulations."""
    engine = DashboardApp.build_engine(DashboardApp._DEFAULT_PARAMS)
    empty_df = _build_robot_table(engine)
    assert ChartBuilder.tasks_completed_over_time(engine.history) is not None
    assert ChartBuilder.average_delivery_time_chart(list(engine.tasks.values())) is not None
    assert ChartBuilder.robot_utilization_chart(empty_df) is not None

    engine.run(steps=60)
    robot_df = _build_robot_table(engine)
    tick_df = StatisticsAnalyzer.tick_logs_dataframe(engine.tick_logs)
    assert len(ChartBuilder.tasks_completed_over_time(engine.history).data) == 2
    assert len(ChartBuilder.robot_utilization_chart(robot_df).data) == 1
    assert len(ChartBuilder.distance_travelled_chart(robot_df).data) == 1
    assert len(ChartBuilder.waiting_time_chart(robot_df).data) == 1
    assert len(ChartBuilder.tasks_by_robot_chart(robot_df).data) == 1
    assert ChartBuilder.robot_timeline_chart(tick_df, "R-1") is not None
