"""Tests for the experimental framework, statistical summaries, CSV export, and dashboard integration."""

from __future__ import annotations

from pathlib import Path

from streamlit.testing.v1 import AppTest

from experiments.run_experiments import ExperimentRunner
from experiments.scenarios import ExperimentSuiteConfig
from visualization.charts import ChartBuilder

APP_PATH = str(Path(__file__).resolve().parent.parent / "app.py")


def test_experimental_suite_reproducibility_and_outputs(tmp_path: Path) -> None:
    """Running the experiment suite produces all required CSVs, stats, and interpretation."""
    cfg = ExperimentSuiteConfig(
        seeds=(42, 101),
        max_steps=2000,
    )
    runner = ExperimentRunner()
    res1 = runner.run_all_experiments(suite_config=cfg, output_dir=tmp_path / "run1")
    res2 = runner.run_all_experiments(suite_config=cfg, output_dir=tmp_path / "run2")

    # Identical seeds produce identical Primary Experiment results
    assert res1.primary_runs.equals(res2.primary_runs)
    assert len(res1.primary_runs) == 10  # 5 scenarios x 2 seeds
    assert list(res1.primary_runs.columns) == [
        "scenario_id",
        "num_robots",
        "random_seed",
        "simulation_duration",
        "completed_tasks",
        "average_delivery_time",
        "throughput",
        "total_distance",
        "robot_utilization",
        "waiting_time",
    ]
    assert (res1.primary_runs["completed_tasks"] == 50).all()

    # Summary includes mean, min, max, std for every scenario
    assert len(res1.primary_summary) == 5
    for col in (
        "simulation_duration_mean",
        "simulation_duration_min",
        "simulation_duration_max",
        "simulation_duration_std",
    ):
        assert col in res1.primary_summary.columns

    # Secondary (BFS vs A*) and Third (First vs Nearest)
    assert set(res1.secondary_summary["algorithm"]) == {"BFS", "A*"}
    assert (res1.secondary_summary["success_rate_mean"] == 100.0).all()
    assert set(res1.third_summary["strategy"]) == {"First Available", "Nearest Available"}

    # All required CSVs & interpretation exist
    for filename in (
        "primary_runs.csv",
        "primary_summary.csv",
        "secondary_pathfinding_runs.csv",
        "secondary_pathfinding_summary.csv",
        "third_strategy_runs.csv",
        "third_strategy_summary.csv",
        "interpretation.md",
        "experiment_config.json",
    ):
        assert (tmp_path / "run1" / filename).exists()

    assert "Fastest Completion" in res1.interpretation
    assert "Highest Throughput" in res1.interpretation
    assert "Pathfinding" in res1.interpretation
    assert "Task Allocation" in res1.interpretation

    # All 6+ experiment charts build cleanly
    assert ChartBuilder.experiment_metric_vs_robots(
        res1.primary_summary, "simulation_duration", "Test", "Ticks"
    ) is not None
    assert ChartBuilder.pathfinding_comparison_chart(res1.secondary_summary) is not None
    assert ChartBuilder.strategy_comparison_chart(res1.third_summary) is not None


def test_dashboard_experimental_results_page_renders() -> None:
    """Experimental Results page renders saved CSVs and charts without errors."""
    at = AppTest.from_file(APP_PATH, default_timeout=20)
    at.run()
    assert not at.exception

    at.sidebar.radio[0].set_value("Experimental Results").run()
    assert not at.exception
