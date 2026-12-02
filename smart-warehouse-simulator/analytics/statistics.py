"""Statistical summary utilities for simulation experiment outputs."""

from __future__ import annotations

import math
from typing import TYPE_CHECKING, Sequence

import pandas as pd

if TYPE_CHECKING:
    from simulation.engine import SimulationEngine, TickLogEntry


class StatisticsAnalyzer:
    """Computes descriptive statistics over simulation metric tables and logs."""

    @staticmethod
    def compute_summary(values: Sequence[float]) -> dict[str, float]:
        """Compute count, mean, sample/population std, min, and max for numeric values."""
        if not values:
            return {"count": 0.0, "mean": 0.0, "std": 0.0, "min": 0.0, "max": 0.0}
        n = len(values)
        mean = sum(values) / n
        variance = sum((v - mean) ** 2 for v in values) / n
        return {
            "count": float(n),
            "mean": round(mean, 4),
            "std": round(math.sqrt(variance), 4),
            "min": float(min(values)),
            "max": float(max(values)),
        }

    @staticmethod
    def robot_performance_dataframe(engine: SimulationEngine) -> pd.DataFrame:
        """Build a per-robot performance DataFrame from an executed SimulationEngine."""
        rows: list[dict[str, object]] = []
        total_steps = engine.current_step
        for robot in engine.robots:
            active_time = (
                max(0, total_steps - robot.total_idle_time - robot.wait_steps)
                if total_steps > 0
                else max(0, robot.total_active_time - robot.wait_steps)
            )
            efficiency = (
                round(robot.tasks_completed / active_time, 4) if active_time > 0 else 0.0
            )
            rows.append(
                {
                    "robot_id": robot.robot_id,
                    "tasks_completed": robot.tasks_completed,
                    "products_collected": robot.products_collected,
                    "distance_travelled": robot.distance_travelled,
                    "active_time": active_time,
                    "idle_time": robot.total_idle_time,
                    "waiting_time": robot.wait_steps,
                    "efficiency": efficiency,
                }
            )
        return pd.DataFrame(rows)

    @staticmethod
    def tick_logs_dataframe(tick_logs: Sequence[TickLogEntry]) -> pd.DataFrame:
        """Convert per-tick robot log entries into a structured Pandas DataFrame."""
        if not tick_logs:
            return pd.DataFrame()
        rows = [
            {
                "tick": entry.tick,
                "robot_id": entry.robot_id,
                "row": entry.position[0],
                "col": entry.position[1],
                "status": entry.status,
                "current_task_id": entry.current_task_id,
                "distance_travelled": entry.distance_travelled,
                "task_completion_events": ",".join(entry.task_completion_events),
                "waiting_event": entry.waiting_event,
            }
            for entry in tick_logs
        ]
        return pd.DataFrame(rows)

    @staticmethod
    def summarize_by_group(
        df: pd.DataFrame,
        group_col: str,
        metric_cols: list[str],
    ) -> pd.DataFrame:
        """Compute mean, std, min, and max for `metric_cols` grouped by `group_col`."""
        if df.empty:
            return pd.DataFrame()
        if group_col not in df.columns:
            raise KeyError(f"Grouping column '{group_col}' not found in DataFrame.")
        missing = [c for c in metric_cols if c not in df.columns]
        if missing:
            raise KeyError(f"Metric columns not found in DataFrame: {missing}")

        return df.groupby(group_col)[metric_cols].agg(["mean", "std", "min", "max"]).reset_index()
