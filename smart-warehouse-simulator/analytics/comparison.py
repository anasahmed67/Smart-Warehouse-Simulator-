"""Comparative analysis across scenarios, fleet sizes, and algorithm configurations."""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass, is_dataclass
from pathlib import Path
from typing import Any, Mapping, Sequence

import pandas as pd

from algorithms.astar import AStarPathfinder, PathfindingResult
from algorithms.bfs import BFSPathfinder
from analytics.metrics import SimulationMetrics
from analytics.statistics import StatisticsAnalyzer
from simulation.engine import TickLogEntry
from simulation.warehouse import Position, Warehouse


@dataclass(frozen=True)
class PathfindingComparison:
    """Comparison of BFS and A* on the same warehouse configuration."""

    bfs: PathfindingResult
    astar: PathfindingResult

    def to_dict(self) -> dict[str, dict[str, object]]:
        """Return comparison metrics for BFS and A* as a plain dictionary."""
        return {
            "bfs": {
                "path_length": self.bfs.path_length,
                "execution_time": self.bfs.execution_time,
                "nodes_explored": self.bfs.nodes_explored,
                "path_found": self.bfs.path_found,
                "path": self.bfs.path,
            },
            "astar": {
                "path_length": self.astar.path_length,
                "execution_time": self.astar.execution_time,
                "nodes_explored": self.astar.nodes_explored,
                "path_found": self.astar.path_found,
                "path": self.astar.path,
            },
        }


def compare_pathfinding(
    warehouse: Warehouse,
    start: Position,
    goal: Position,
) -> PathfindingComparison:
    """Run BFS and A* on the same warehouse configuration and return comparison metrics."""
    bfs_result = BFSPathfinder().find_path_with_metrics(warehouse, start, goal)
    astar_result = AStarPathfinder().find_path_with_metrics(warehouse, start, goal)
    return PathfindingComparison(bfs=bfs_result, astar=astar_result)


class FleetComparison:
    """Builds comparison tables from multiple SimulationMetrics records and exports results."""

    @staticmethod
    def to_dataframe(records: Sequence[SimulationMetrics]) -> pd.DataFrame:
        """Convert a sequence of SimulationMetrics into a structured Pandas DataFrame."""
        if not records:
            return pd.DataFrame()
        return pd.DataFrame([asdict(record) for record in records])

    @staticmethod
    def compare_scenarios(
        scenarios: Mapping[str, SimulationMetrics] | Sequence[tuple[str, SimulationMetrics]],
    ) -> pd.DataFrame:
        """Compare multiple named simulation runs across key operational metrics."""
        items = list(scenarios.items()) if isinstance(scenarios, Mapping) else list(scenarios)
        if not items:
            return pd.DataFrame()

        rows = [
            {
                "scenario": name,
                "num_robots": metrics.num_robots,
                "total_completion_time": metrics.total_simulation_time,
                "completed_tasks": metrics.completed_tasks,
                "task_completion_rate": metrics.task_completion_rate,
                "average_delivery_time": metrics.average_delivery_time,
                "throughput": metrics.throughput,
                "tasks_per_minute": metrics.tasks_per_minute,
                "robot_utilization": metrics.robot_utilization,
                "total_distance": metrics.total_distance_travelled,
                "average_waiting_time": metrics.average_waiting_time,
                "collision_avoidance_events": metrics.collision_avoidance_events,
                "deadlock_recovery_events": metrics.deadlock_recovery_events,
            }
            for name, metrics in items
        ]
        return pd.DataFrame(rows)

    @staticmethod
    def export_csv(
        data: pd.DataFrame | Sequence[SimulationMetrics],
        output_path: str | Path,
    ) -> Path:
        """Export a comparison DataFrame or metrics sequence to a CSV file."""
        df = data if isinstance(data, pd.DataFrame) else FleetComparison.to_dataframe(data)
        target = Path(output_path)
        target.parent.mkdir(parents=True, exist_ok=True)
        df.to_csv(target, index=False)
        return target

    @staticmethod
    def export_tick_logs_csv(
        tick_logs: Sequence[TickLogEntry],
        output_path: str | Path,
    ) -> Path:
        """Export per-tick simulation logs to a CSV file."""
        df = StatisticsAnalyzer.tick_logs_dataframe(tick_logs)
        target = Path(output_path)
        target.parent.mkdir(parents=True, exist_ok=True)
        df.to_csv(target, index=False)
        return target

    @staticmethod
    def export_scenario_config_json(
        config: Any,
        output_path: str | Path,
        metadata: Mapping[str, Any] | None = None,
    ) -> Path:
        """Save a scenario configuration (dataclass or mapping) as JSON."""
        if is_dataclass(config) and not isinstance(config, type):
            payload: dict[str, Any] = asdict(config)
        elif isinstance(config, Mapping):
            payload = dict(config)
        else:
            raise TypeError("config must be a dataclass instance or mapping.")

        # Convert Path objects to strings for JSON serialization
        for key, value in list(payload.items()):
            if isinstance(value, Path):
                payload[key] = str(value)

        if metadata:
            payload["metadata"] = dict(metadata)

        target = Path(output_path)
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(json.dumps(payload, indent=2, default=str), encoding="utf-8")
        return target


def compare_scenarios(
    scenarios: Mapping[str, SimulationMetrics] | Sequence[tuple[str, SimulationMetrics]],
) -> pd.DataFrame:
    """Convenience wrapper around `FleetComparison.compare_scenarios`."""
    return FleetComparison.compare_scenarios(scenarios)
