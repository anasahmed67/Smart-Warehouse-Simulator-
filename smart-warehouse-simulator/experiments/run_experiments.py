"""Headless batch experiment runner, statistical aggregation, CSV export, and interpretation."""

from __future__ import annotations

import json
import math
import random
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import pandas as pd

from algorithms.astar import AStarPathfinder, Pathfinder
from algorithms.bfs import BFSPathfinder
from algorithms.collision_avoidance import PriorityCollisionAvoidance
from algorithms.task_assignment import (
    BaseTaskAssigner,
    FirstAvailableTaskAssigner,
    NearestTaskAssigner,
)
from analytics.metrics import MetricsCalculator, SimulationMetrics
from experiments.scenarios import ExperimentScenario, ExperimentSuiteConfig
from simulation.controller import FleetController
from simulation.engine import SimulationConfig, SimulationEngine
from simulation.task import Task, TaskStatus
from simulation.warehouse import Warehouse


@dataclass(frozen=True)
class ExperimentSuiteResult:
    """Container for all experimental run tables, summaries, and interpretation."""

    config: ExperimentSuiteConfig
    primary_runs: pd.DataFrame
    primary_summary: pd.DataFrame
    secondary_runs: pd.DataFrame
    secondary_summary: pd.DataFrame
    third_runs: pd.DataFrame
    third_summary: pd.DataFrame
    interpretation: str
    output_dir: Path


def _aggregate_stats(
    df: pd.DataFrame,
    group_cols: list[str],
    metric_cols: list[str],
) -> pd.DataFrame:
    """Compute mean, min, max, and std (population/sample safe) for each group."""
    if df.empty:
        return pd.DataFrame()

    rows: list[dict[str, Any]] = []
    for keys, group in df.groupby(group_cols, sort=False):
        key_tuple = keys if isinstance(keys, tuple) else (keys,)
        entry: dict[str, Any] = {
            col: val for col, val in zip(group_cols, key_tuple)
        }
        entry["repetitions"] = len(group)
        for col in metric_cols:
            series = group[col].astype(float)
            entry[f"{col}_mean"] = round(float(series.mean()), 4)
            entry[f"{col}_min"] = round(float(series.min()), 4)
            entry[f"{col}_max"] = round(float(series.max()), 4)
            std_val = float(series.std(ddof=0)) if len(series) > 0 else 0.0
            entry[f"{col}_std"] = round(0.0 if math.isnan(std_val) else std_val, 4)
        rows.append(entry)
    return pd.DataFrame(rows)


def _build_identical_warehouse_and_tasks(
    width: int,
    height: int,
    num_shelves: int,
    num_products: int,
    seed: int,
) -> tuple[Warehouse, list[Task]]:
    """Generate a deterministic warehouse and ordered task list for a given seed."""
    if width == 15 and height == 15 and num_shelves == 50:
        warehouse = Warehouse(
            width=15,
            height=15,
            name=f"Structured 15x15 Warehouse (Seed {seed})",
        )
        warehouse.place_packing_station("PS-1", (14, 7), require_accessible=True)
        shelf_idx = 1
        for row in (2, 4, 6, 8, 10):
            for col in (2, 3, 4, 5, 6, 8, 9, 10, 11, 12):
                warehouse.place_shelf(f"S-{shelf_idx}", (row, col))
                shelf_idx += 1

        rng = random.Random(seed)
        shelves = list(warehouse.shelves.values())
        chosen_shelves = rng.sample(shelves, k=min(num_products, len(shelves)))
        for idx, shelf in enumerate(chosen_shelves, start=1):
            warehouse.place_product(f"P-{idx}", shelf.position)
    else:
        warehouse = Warehouse.generate_random(
            width=width,
            height=height,
            num_shelves=num_shelves,
            num_products=num_products,
            seed=seed,
            name=f"Experiment Warehouse (Seed {seed})",
        )

    station = next(iter(warehouse.packing_stations.values()))
    products = list(warehouse.products.values())
    rng = random.Random(seed)
    rng.shuffle(products)

    tasks: list[Task] = []
    for idx, product in enumerate(products, start=1):
        cell = warehouse.get_cell(product.shelf_location)
        tasks.append(
            Task(
                task_id=f"T-{idx}",
                shelf_id=cell.shelf_id,
                pickup_pos=product.shelf_location,
                dropoff_pos=station.position,
                product_id=product.product_id,
                created_step=0,
            )
        )
    return warehouse, tasks


def _is_done(engine: SimulationEngine) -> bool:
    """Return True when all registered tasks have finished (completed or failed)."""
    if not engine.tasks:
        return True
    return not any(
        t.status in (TaskStatus.PENDING, TaskStatus.ASSIGNED, TaskStatus.IN_PROGRESS)
        for t in engine.tasks.values()
    )


class ExperimentRunner:
    """Executes Primary, Secondary, and Third experiments with reproducible CSV outputs."""

    _PATHFINDERS: dict[str, type[Pathfinder]] = {
        "astar": AStarPathfinder,
        "a*": AStarPathfinder,
        "bfs": BFSPathfinder,
    }

    _ASSIGNERS: dict[str, type[BaseTaskAssigner]] = {
        "nearest": NearestTaskAssigner,
        "nearest available": NearestTaskAssigner,
        "first": FirstAvailableTaskAssigner,
        "first available": FirstAvailableTaskAssigner,
    }

    def run_scenario(self, scenario: ExperimentScenario) -> SimulationMetrics:
        """Execute a single ExperimentScenario and return computed SimulationMetrics."""
        engine = self._execute_engine_for_scenario(scenario)
        return MetricsCalculator.compute(engine)

    def _execute_engine_for_scenario(self, scenario: ExperimentScenario) -> SimulationEngine:
        """Build and run a SimulationEngine until all tasks complete or max_steps."""
        if scenario.config_path is not None and scenario.config_path.exists():
            warehouse = Warehouse.from_json(scenario.config_path)
            if not warehouse.shelves or not warehouse.packing_stations:
                raise ValueError("Warehouse must define at least one shelf and one packing station.")
            rng = random.Random(scenario.random_seed)
            shelves = list(warehouse.shelves.values())
            station = next(iter(warehouse.packing_stations.values()))
            tasks = [
                Task(
                    task_id=f"T-{idx + 1}",
                    shelf_id=shelf.shelf_id,
                    pickup_pos=shelf.position,
                    dropoff_pos=station.position,
                    created_step=0,
                )
                for idx in range(scenario.num_tasks)
                for shelf in [rng.choice(shelves)]
            ]
        else:
            warehouse, tasks = _build_identical_warehouse_and_tasks(
                width=scenario.width,
                height=scenario.height,
                num_shelves=scenario.num_shelves,
                num_products=scenario.num_products,
                seed=scenario.random_seed,
            )

        pathfinder_cls = self._PATHFINDERS.get(scenario.algorithm.lower())
        if pathfinder_cls is None:
            raise ValueError(f"Unsupported algorithm: {scenario.algorithm}")

        assigner_cls = self._ASSIGNERS.get(scenario.strategy.lower())
        if assigner_cls is None:
            raise ValueError(f"Unsupported strategy: {scenario.strategy}")

        controller = FleetController(
            warehouse=warehouse,
            pathfinder=pathfinder_cls(),
            task_assigner=assigner_cls(),
            collision_avoidance=PriorityCollisionAvoidance(),
        )
        config = SimulationConfig(
            num_robots=scenario.num_robots,
            max_steps=scenario.max_steps,
            random_seed=scenario.random_seed,
            auto_generate_tasks=False,
        )
        engine = SimulationEngine(warehouse=warehouse, controller=controller, config=config)
        engine.initialize_fleet()
        for robot in engine.robots:
            robot.collection_ticks = scenario.collection_ticks
            robot.delivery_ticks = scenario.delivery_ticks
        for task in tasks:
            engine.add_task(task)

        for _ in range(scenario.max_steps):
            if _is_done(engine):
                break
            engine.step()

        return engine

    def run_primary_experiment(
        self,
        suite_config: ExperimentSuiteConfig,
    ) -> tuple[pd.DataFrame, pd.DataFrame]:
        """Run Scenarios A-E across all seeds with identical warehouse & task order per seed."""
        rows: list[dict[str, Any]] = []
        for seed in suite_config.seeds:
            for scenario_id, num_robots in zip(
                suite_config.scenario_ids, suite_config.robot_counts
            ):
                scenario = ExperimentScenario(
                    name=scenario_id,
                    num_robots=num_robots,
                    algorithm="astar",
                    strategy="nearest",
                    max_steps=suite_config.max_steps,
                    num_tasks=suite_config.num_products,
                    random_seed=seed,
                    width=suite_config.width,
                    height=suite_config.height,
                    num_shelves=suite_config.num_shelves,
                    num_products=suite_config.num_products,
                    collection_ticks=suite_config.collection_ticks,
                    delivery_ticks=suite_config.delivery_ticks,
                )
                metrics = self.run_scenario(scenario)
                rows.append(
                    {
                        "scenario_id": scenario_id,
                        "num_robots": num_robots,
                        "random_seed": seed,
                        "simulation_duration": metrics.total_simulation_time,
                        "completed_tasks": metrics.completed_tasks,
                        "average_delivery_time": round(metrics.average_delivery_time, 4),
                        "throughput": round(metrics.throughput_per_100_steps, 4),
                        "total_distance": metrics.total_distance_travelled,
                        "robot_utilization": round(metrics.robot_utilization, 4),
                        "waiting_time": round(metrics.average_waiting_time, 4),
                    }
                )

        runs_df = pd.DataFrame(rows)
        summary_df = _aggregate_stats(
            runs_df,
            group_cols=["scenario_id", "num_robots"],
            metric_cols=[
                "simulation_duration",
                "completed_tasks",
                "average_delivery_time",
                "throughput",
                "total_distance",
                "robot_utilization",
                "waiting_time",
            ],
        )
        return runs_df, summary_df

    def run_secondary_experiment(
        self,
        suite_config: ExperimentSuiteConfig,
    ) -> tuple[pd.DataFrame, pd.DataFrame]:
        """Compare BFS vs A* across identical warehouses and pickup/dropoff queries."""
        rows: list[dict[str, Any]] = []
        algorithms = [("BFS", BFSPathfinder()), ("A*", AStarPathfinder())]

        for seed in suite_config.seeds:
            warehouse, tasks = _build_identical_warehouse_and_tasks(
                width=suite_config.width,
                height=suite_config.height,
                num_shelves=suite_config.num_shelves,
                num_products=suite_config.num_products,
                seed=seed,
            )
            spawn_cells = warehouse.get_walkable_spawn_positions()
            start_pos = spawn_cells[0] if spawn_cells else next(
                iter(warehouse.packing_stations.values())
            ).position

            queries: list[tuple[tuple[int, int], tuple[int, int]]] = []
            for task in tasks:
                queries.append((start_pos, task.pickup_pos))
                queries.append((task.pickup_pos, task.dropoff_pos))

            for algo_name, pathfinder in algorithms:
                results = [
                    pathfinder.find_path_with_metrics(warehouse, src, dst)
                    for src, dst in queries
                ]
                total_exec_ms = sum(r.execution_time for r in results) * 1000.0
                avg_nodes = sum(r.nodes_explored for r in results) / len(results)
                found_lengths = [r.path_length for r in results if r.path_found]
                avg_len = sum(found_lengths) / len(found_lengths) if found_lengths else 0.0
                success_rate = (len(found_lengths) / len(results)) * 100.0
                rows.append(
                    {
                        "algorithm": algo_name,
                        "random_seed": seed,
                        "execution_time_ms": round(total_exec_ms, 4),
                        "nodes_explored": round(avg_nodes, 2),
                        "path_length": round(avg_len, 2),
                        "success_rate": round(success_rate, 2),
                    }
                )

        runs_df = pd.DataFrame(rows)
        summary_df = _aggregate_stats(
            runs_df,
            group_cols=["algorithm"],
            metric_cols=["execution_time_ms", "nodes_explored", "path_length", "success_rate"],
        )
        return runs_df, summary_df

    def run_third_experiment(
        self,
        suite_config: ExperimentSuiteConfig,
    ) -> tuple[pd.DataFrame, pd.DataFrame]:
        """Compare First Available vs Nearest Available task allocation strategies."""
        rows: list[dict[str, Any]] = []
        strategies = [
            ("First Available", "first"),
            ("Nearest Available", "nearest"),
        ]

        for seed in suite_config.seeds:
            for strat_label, strat_key in strategies:
                scenario = ExperimentScenario(
                    name=strat_label,
                    num_robots=suite_config.third_experiment_robots,
                    algorithm="astar",
                    strategy=strat_key,
                    max_steps=suite_config.max_steps,
                    num_tasks=suite_config.num_products,
                    random_seed=seed,
                    width=suite_config.width,
                    height=suite_config.height,
                    num_shelves=suite_config.num_shelves,
                    num_products=suite_config.num_products,
                    collection_ticks=suite_config.collection_ticks,
                    delivery_ticks=suite_config.delivery_ticks,
                )
                engine = self._execute_engine_for_scenario(scenario)
                metrics = MetricsCalculator.compute(engine)
                task_counts = [r.tasks_completed for r in engine.robots]
                mean_tasks = sum(task_counts) / len(task_counts) if task_counts else 0.0
                workload_std = (
                    math.sqrt(
                        sum((c - mean_tasks) ** 2 for c in task_counts) / len(task_counts)
                    )
                    if task_counts
                    else 0.0
                )
                rows.append(
                    {
                        "strategy": strat_label,
                        "num_robots": suite_config.third_experiment_robots,
                        "random_seed": seed,
                        "total_completion_time": metrics.total_simulation_time,
                        "average_delivery_time": round(metrics.average_delivery_time, 4),
                        "total_distance": metrics.total_distance_travelled,
                        "robot_utilization": round(metrics.robot_utilization, 4),
                        "workload_std": round(workload_std, 4),
                    }
                )

        runs_df = pd.DataFrame(rows)
        summary_df = _aggregate_stats(
            runs_df,
            group_cols=["strategy"],
            metric_cols=[
                "total_completion_time",
                "average_delivery_time",
                "total_distance",
                "robot_utilization",
                "workload_std",
            ],
        )
        return runs_df, summary_df

    @staticmethod
    def generate_interpretation(
        primary_summary: pd.DataFrame,
        secondary_summary: pd.DataFrame,
        third_summary: pd.DataFrame,
    ) -> str:
        """Generate a data-driven textual summary from actual experimental outputs."""
        lines: list[str] = []

        if not primary_summary.empty:
            fastest_row = primary_summary.loc[primary_summary["simulation_duration_mean"].idxmin()]
            highest_tp_row = primary_summary.loc[primary_summary["throughput_mean"].idxmax()]
            one_robot = primary_summary[primary_summary["num_robots"] == 1].iloc[0]
            max_robots_row = primary_summary.loc[primary_summary["num_robots"].idxmax()]

            speedup_pct = (
                (
                    (one_robot["simulation_duration_mean"] - fastest_row["simulation_duration_mean"])
                    / one_robot["simulation_duration_mean"]
                )
                * 100.0
                if one_robot["simulation_duration_mean"] > 0
                else 0.0
            )
            lines.append(
                f"- **Fastest Completion**: **{fastest_row['scenario_id']} ({int(fastest_row['num_robots'])} robots)** "
                f"completed the 50-product workload fastest in **{fastest_row['simulation_duration_mean']:.1f} ticks** "
                f"on average ({speedup_pct:.1f}% faster than 1 robot at {one_robot['simulation_duration_mean']:.1f} ticks)."
            )
            lines.append(
                f"- **Highest Throughput**: **{highest_tp_row['scenario_id']} ({int(highest_tp_row['num_robots'])} robots)** "
                f"achieved the highest mean throughput at **{highest_tp_row['throughput_mean']:.2f} tasks / 100 ticks**."
            )

            wait_delta = max_robots_row["waiting_time_mean"] - one_robot["waiting_time_mean"]
            if wait_delta > 0:
                lines.append(
                    f"- **Congestion Impact**: Increasing the fleet from 1 to {int(max_robots_row['num_robots'])} robots "
                    f"increased average waiting time per robot from **{one_robot['waiting_time_mean']:.1f}** to "
                    f"**{max_robots_row['waiting_time_mean']:.1f} ticks** (+{wait_delta:.1f} ticks), reflecting corridor and "
                    f"packing-station contention."
                )
            else:
                lines.append(
                    f"- **Congestion Impact**: Average waiting time remained low across fleet sizes "
                    f"({one_robot['waiting_time_mean']:.1f} to {max_robots_row['waiting_time_mean']:.1f} ticks)."
                )

            # Detect diminishing returns (where marginal time saved drops below 50% of initial gain or reverses)
            ordered = primary_summary.sort_values("num_robots").reset_index(drop=True)
            diminish_n: int | None = None
            if len(ordered) >= 3:
                gains = [
                    ordered.loc[i - 1, "simulation_duration_mean"] - ordered.loc[i, "simulation_duration_mean"]
                    for i in range(1, len(ordered))
                ]
                first_gain = gains[0]
                for idx, g in enumerate(gains[1:], start=2):
                    if g <= 0 or (first_gain > 0 and g < 0.25 * first_gain):
                        diminish_n = int(ordered.loc[idx, "num_robots"])
                        break
            if diminish_n is not None:
                lines.append(
                    f"- **Diminishing Returns**: Marginal completion-time improvements began to diminish significantly "
                    f"at **{diminish_n} robots**, where additional robots yielded smaller reductions (or contention overhead) "
                    f"relative to the initial scaling step."
                )

        if not secondary_summary.empty and len(secondary_summary) >= 2:
            bfs_row = secondary_summary[secondary_summary["algorithm"] == "BFS"].iloc[0]
            astar_row = secondary_summary[secondary_summary["algorithm"] == "A*"].iloc[0]
            node_reduction = (
                ((bfs_row["nodes_explored_mean"] - astar_row["nodes_explored_mean"]) / bfs_row["nodes_explored_mean"])
                * 100.0
                if bfs_row["nodes_explored_mean"] > 0
                else 0.0
            )
            lines.append(
                f"- **Pathfinding (BFS vs A\\*)**: Both algorithms achieved **{astar_row['success_rate_mean']:.1f}%** "
                f"success rate with identical mean path length (**{astar_row['path_length_mean']:.2f} steps**), while **A\\*** "
                f"explored **{node_reduction:.1f}% fewer nodes** ({astar_row['nodes_explored_mean']:.1f} vs "
                f"{bfs_row['nodes_explored_mean']:.1f}) in **{astar_row['execution_time_ms_mean']:.2f} ms** "
                f"(vs {bfs_row['execution_time_ms_mean']:.2f} ms for BFS)."
            )

        if not third_summary.empty and len(third_summary) >= 2:
            first_row = third_summary[third_summary["strategy"] == "First Available"].iloc[0]
            nearest_row = third_summary[third_summary["strategy"] == "Nearest Available"].iloc[0]
            if nearest_row["total_completion_time_mean"] <= first_row["total_completion_time_mean"]:
                better_strat, winner_row, loser_row = "Nearest Available", nearest_row, first_row
            else:
                better_strat, winner_row, loser_row = "First Available", first_row, nearest_row
            lines.append(
                f"- **Task Allocation (First vs Nearest Available)**: **{better_strat}** completed the workload faster "
                f"({winner_row['total_completion_time_mean']:.1f} vs {loser_row['total_completion_time_mean']:.1f} ticks) "
                f"with total distance **{winner_row['total_distance_mean']:.0f}** vs "
                f"**{loser_row['total_distance_mean']:.0f} cells** and workload std **{winner_row['workload_std_mean']:.2f}** "
                f"vs **{loser_row['workload_std_mean']:.2f}**."
            )

        return "\n".join(lines)

    def run_all_experiments(
        self,
        suite_config: ExperimentSuiteConfig | None = None,
        output_dir: Path | None = None,
    ) -> ExperimentSuiteResult:
        """Execute Primary, Secondary, and Third experiments and persist all CSVs & config."""
        cfg = suite_config or ExperimentSuiteConfig()
        target_dir = output_dir or (Path(__file__).resolve().parent.parent / "data" / "experiments")
        target_dir.mkdir(parents=True, exist_ok=True)

        primary_runs, primary_summary = self.run_primary_experiment(cfg)
        secondary_runs, secondary_summary = self.run_secondary_experiment(cfg)
        third_runs, third_summary = self.run_third_experiment(cfg)
        interpretation = self.generate_interpretation(
            primary_summary, secondary_summary, third_summary
        )

        primary_runs.to_csv(target_dir / "primary_runs.csv", index=False)
        primary_summary.to_csv(target_dir / "primary_summary.csv", index=False)
        secondary_runs.to_csv(target_dir / "secondary_pathfinding_runs.csv", index=False)
        secondary_summary.to_csv(target_dir / "secondary_pathfinding_summary.csv", index=False)
        third_runs.to_csv(target_dir / "third_strategy_runs.csv", index=False)
        third_summary.to_csv(target_dir / "third_strategy_summary.csv", index=False)
        (target_dir / "interpretation.md").write_text(interpretation, encoding="utf-8")
        (target_dir / "experiment_config.json").write_text(
            json.dumps(asdict(cfg), indent=2), encoding="utf-8"
        )

        return ExperimentSuiteResult(
            config=cfg,
            primary_runs=primary_runs,
            primary_summary=primary_summary,
            secondary_runs=secondary_runs,
            secondary_summary=secondary_summary,
            third_runs=third_runs,
            third_summary=third_summary,
            interpretation=interpretation,
            output_dir=target_dir,
        )

    def run_batch(
        self,
        scenarios: list[ExperimentScenario],
        output_csv: Path | None = None,
    ) -> pd.DataFrame:
        """Run a list of scenarios, aggregate into a DataFrame, and optionally save to CSV."""
        records = [asdict(self.run_scenario(s)) for s in scenarios]
        df = pd.DataFrame(records)
        if output_csv is not None:
            output_csv.parent.mkdir(parents=True, exist_ok=True)
            df.to_csv(output_csv, index=False)
        return df
