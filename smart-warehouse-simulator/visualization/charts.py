"""Interactive Plotly chart builders for warehouse analytics."""

from __future__ import annotations

from typing import Iterable, Sequence

import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
from plotly.subplots import make_subplots

from simulation.engine import SimulationSnapshot
from simulation.task import Task, TaskStatus

_PRIMARY_BLUE = "#1D4ED8"
_SUCCESS_GREEN = "#15803D"
_WARNING_ORANGE = "#D97706"
_CRITICAL_RED = "#FF4D00"
_SLATE_GRAY = "#4A463E"
_CHARCOAL = "#111111"
_BORDER_GRAY = "#111111"


def _apply_industrial_layout(
    fig: go.Figure,
    title: str,
    x_title: str = "",
    y_title: str = "",
    height: int = 360,
    show_legend: bool = False,
) -> go.Figure:
    """Apply consistent minimal retro-neobrutalist styling to a Plotly figure."""
    top_margin = 78 if show_legend else 56
    fig.update_layout(
        title=dict(
            text=title,
            x=0.01,
            xanchor="left",
            y=0.97,
            yanchor="top",
            font=dict(size=14, color=_CHARCOAL, family="Archivo, sans-serif"),
        ),
        plot_bgcolor="#FFFDF8",
        paper_bgcolor="#FFFDF8",
        font=dict(color=_CHARCOAL, family="JetBrains Mono, monospace", size=11),
        showlegend=show_legend,
        legend=dict(
            orientation="h",
            yanchor="bottom",
            y=1.02,
            xanchor="left",
            x=0.0,
            bgcolor="rgba(255, 253, 248, 0.9)",
            bordercolor="#D6CFC0",
            borderwidth=1,
            font=dict(size=10.5, color=_CHARCOAL),
        ),
        xaxis=dict(
            title=dict(text=x_title, font=dict(size=11.5, color=_CHARCOAL), standoff=10),
            gridcolor="#EAE3D2",
            linecolor=_BORDER_GRAY,
            linewidth=2,
            zeroline=False,
            automargin=True,
            tickfont=dict(size=10.5, color=_SLATE_GRAY),
        ),
        yaxis=dict(
            title=dict(text=y_title, font=dict(size=11.5, color=_CHARCOAL), standoff=10),
            gridcolor="#EAE3D2",
            linecolor=_BORDER_GRAY,
            linewidth=2,
            zeroline=False,
            automargin=True,
            tickfont=dict(size=10.5, color=_SLATE_GRAY),
        ),
        margin=dict(l=56, r=24, t=top_margin, b=52),
        height=height,
    )
    return fig


def _add_bar_headroom(
    fig: go.Figure,
    values: Iterable[float | int],
    *,
    secondary_y: bool | None = None,
    min_top: float = 1.0,
) -> None:
    """Add ~18% vertical headroom so 'outside' bar text labels never clip."""
    numeric = [float(v) for v in values if pd.notna(v)]
    peak = max(numeric) if numeric else 0.0
    upper = max(min_top, peak * 1.18) if peak > 0 else min_top
    if secondary_y is None:
        fig.update_yaxes(range=[0, upper])
    else:
        fig.update_yaxes(range=[0, upper], secondary_y=secondary_y)


def _empty_figure(title: str, message: str = "Run simulation to generate data") -> go.Figure:
    """Return a clean placeholder figure when no simulation data is available yet."""
    fig = go.Figure()
    fig.add_annotation(
        text=message,
        xref="paper",
        yref="paper",
        x=0.5,
        y=0.5,
        showarrow=False,
        font=dict(size=13, color=_SLATE_GRAY),
    )
    fig.update_xaxes(visible=False)
    fig.update_yaxes(visible=False)
    return _apply_industrial_layout(fig, title=title)


class ChartBuilder:
    """Builds standardized Plotly figures from experiment and simulation data."""

    @staticmethod
    def throughput_by_fleet_size(df: pd.DataFrame) -> go.Figure:
        """Plot throughput per 100 steps against the number of robots."""
        if df.empty:
            return _empty_figure("Throughput vs. Fleet Size")

        fig = px.line(
            df,
            x="num_robots",
            y="throughput_per_100_steps",
            markers=True,
            labels={
                "num_robots": "Number of Robots",
                "throughput_per_100_steps": "Throughput (Tasks / 100 Steps)",
            },
            color_discrete_sequence=[_PRIMARY_BLUE],
        )
        return _apply_industrial_layout(
            fig,
            "Throughput vs. Fleet Size",
            "Number of Robots",
            "Throughput (Tasks / 100 Steps)",
        )

    @staticmethod
    def utilization_by_fleet_size(df: pd.DataFrame) -> go.Figure:
        """Plot robot fleet utilization against the number of robots."""
        if df.empty:
            return _empty_figure("Robot Utilization vs. Fleet Size")

        fig = px.bar(
            df,
            x="num_robots",
            y="robot_utilization",
            labels={
                "num_robots": "Number of Robots",
                "robot_utilization": "Utilization (%)",
            },
            color_discrete_sequence=[_PRIMARY_BLUE],
        )
        _add_bar_headroom(fig, df["robot_utilization"], min_top=100.0)
        return _apply_industrial_layout(
            fig,
            "Robot Utilization vs. Fleet Size",
            "Number of Robots",
            "Utilization (%)",
        )

    @staticmethod
    def tasks_completed_over_time(history: Sequence[SimulationSnapshot]) -> go.Figure:
        """Plot cumulative completed tasks and pending tasks over simulation ticks."""
        if not history:
            return _empty_figure("Tasks Completed Over Time")

        steps = [s.step for s in history]
        completed = [s.completed_tasks for s in history]
        pending = [s.pending_tasks for s in history]

        fig = go.Figure()
        fig.add_trace(
            go.Scatter(
                x=steps,
                y=completed,
                mode="lines",
                name="Completed Tasks",
                line=dict(color=_SUCCESS_GREEN, width=2.5),
            )
        )
        fig.add_trace(
            go.Scatter(
                x=steps,
                y=pending,
                mode="lines",
                name="Pending Tasks",
                line=dict(color=_WARNING_ORANGE, width=2, dash="dot"),
            )
        )
        fig.update_layout(hovermode="x unified")
        return _apply_industrial_layout(
            fig,
            "Tasks Completed Over Time",
            "Simulation Tick",
            "Number of Tasks",
            show_legend=True,
        )

    @staticmethod
    def average_delivery_time_chart(tasks: Sequence[Task]) -> go.Figure:
        """Plot delivery duration per completed task and the running average."""
        completed = [
            t
            for t in tasks
            if t.status == TaskStatus.COMPLETED
            and t.completed_step is not None
            and t.total_delivery_duration is not None
        ]
        if not completed:
            return _empty_figure("Average Delivery Time", "No completed deliveries yet")

        completed.sort(key=lambda t: t.completed_step or 0)
        task_ids = [t.task_id for t in completed]
        durations = [float(t.total_delivery_duration or 0) for t in completed]
        running_avg = [sum(durations[: i + 1]) / (i + 1) for i in range(len(durations))]

        fig = go.Figure()
        fig.add_trace(
            go.Bar(
                x=task_ids,
                y=durations,
                name="Task Delivery Time",
                marker_color="#93c5fd",
                hovertemplate="Task %{x}<br>Duration: %{y:.0f} ticks<extra></extra>",
            )
        )
        fig.add_trace(
            go.Scatter(
                x=task_ids,
                y=running_avg,
                mode="lines+markers",
                name="Running Average",
                line=dict(color=_PRIMARY_BLUE, width=2.5),
                marker=dict(size=6),
                hovertemplate="Task %{x}<br>Running Avg: %{y:.2f} ticks<extra></extra>",
            )
        )
        fig.update_xaxes(tickangle=-30 if len(task_ids) > 10 else 0)
        return _apply_industrial_layout(
            fig,
            "Average Delivery Time",
            "Completed Task",
            "Delivery Duration (Ticks)",
            show_legend=True,
        )

    @staticmethod
    def robot_utilization_chart(robot_df: pd.DataFrame) -> go.Figure:
        """Plot per-robot utilization percentage."""
        if robot_df.empty:
            return _empty_figure("Robot Utilization (%)")

        fig = go.Figure(
            go.Bar(
                x=robot_df["robot_id"],
                y=robot_df["utilization_pct"],
                marker_color=_PRIMARY_BLUE,
                text=[f"{v:.1f}%" for v in robot_df["utilization_pct"]],
                textposition="outside",
                cliponaxis=False,
                hovertemplate="<b>%{x}</b><br>Utilization: %{y:.1f}%<extra></extra>",
            )
        )
        fig.update_yaxes(range=[0, 115])
        return _apply_industrial_layout(
            fig,
            "Robot Utilization (%)",
            "Robot ID",
            "Utilization (%)",
        )

    @staticmethod
    def distance_travelled_chart(robot_df: pd.DataFrame) -> go.Figure:
        """Plot distance travelled by each robot."""
        if robot_df.empty:
            return _empty_figure("Distance Travelled by Robot")

        fig = go.Figure(
            go.Bar(
                x=robot_df["robot_id"],
                y=robot_df["distance_travelled"],
                marker_color=_PRIMARY_BLUE,
                text=robot_df["distance_travelled"],
                textposition="outside",
                cliponaxis=False,
                hovertemplate="<b>%{x}</b><br>Distance: %{y} cells<extra></extra>",
            )
        )
        _add_bar_headroom(fig, robot_df["distance_travelled"], min_top=5.0)
        return _apply_industrial_layout(
            fig,
            "Distance Travelled by Robot",
            "Robot ID",
            "Cells Moved",
        )

    @staticmethod
    def waiting_time_chart(robot_df: pd.DataFrame) -> go.Figure:
        """Plot waiting time (ticks spent waiting) per robot."""
        if robot_df.empty:
            return _empty_figure("Waiting Time by Robot")

        fig = go.Figure(
            go.Bar(
                x=robot_df["robot_id"],
                y=robot_df["waiting_time"],
                marker_color=_WARNING_ORANGE,
                text=robot_df["waiting_time"],
                textposition="outside",
                cliponaxis=False,
                hovertemplate="<b>%{x}</b><br>Waiting: %{y} ticks<extra></extra>",
            )
        )
        _add_bar_headroom(fig, robot_df["waiting_time"], min_top=5.0)
        return _apply_industrial_layout(
            fig,
            "Waiting Time by Robot",
            "Robot ID",
            "Wait Steps (Ticks)",
        )

    @staticmethod
    def tasks_by_robot_chart(robot_df: pd.DataFrame) -> go.Figure:
        """Plot number of tasks completed by each robot."""
        if robot_df.empty:
            return _empty_figure("Tasks Completed by Each Robot")

        fig = go.Figure(
            go.Bar(
                x=robot_df["robot_id"],
                y=robot_df["tasks_completed"],
                marker_color=_SUCCESS_GREEN,
                text=robot_df["tasks_completed"],
                textposition="outside",
                cliponaxis=False,
                hovertemplate="<b>%{x}</b><br>Completed: %{y} tasks<extra></extra>",
            )
        )
        _add_bar_headroom(fig, robot_df["tasks_completed"], min_top=3.0)
        return _apply_industrial_layout(
            fig,
            "Tasks Completed by Each Robot",
            "Robot ID",
            "Completed Tasks",
        )

    @staticmethod
    def scenario_comparison_chart(
        df: pd.DataFrame,
        metric_col: str,
        title: str,
        y_title: str,
        color: str = _PRIMARY_BLUE,
    ) -> go.Figure:
        """Plot a side-by-side bar comparison across saved scenarios for a given metric."""
        if df.empty or metric_col not in df.columns:
            return _empty_figure(title, "Select at least one scenario to compare")

        fig = go.Figure(
            go.Bar(
                x=df["Scenario"],
                y=df[metric_col],
                marker_color=color,
                text=[
                    f"{v:.2f}" if isinstance(v, float) else str(v)
                    for v in df[metric_col]
                ],
                textposition="outside",
                cliponaxis=False,
                hovertemplate=f"<b>%{{x}}</b><br>{y_title}: %{{y}}<extra></extra>",
            )
        )
        _add_bar_headroom(fig, df[metric_col], min_top=1.0)
        long_labels = len(df) > 3 or any(len(str(s)) > 14 for s in df["Scenario"])
        fig.update_xaxes(tickangle=-20 if long_labels else 0)
        return _apply_industrial_layout(fig, title, "Scenario", y_title)

    @staticmethod
    def robot_timeline_chart(tick_logs_df: pd.DataFrame, robot_id: str) -> go.Figure:
        """Plot cumulative distance and waiting events over time for a single robot."""
        if tick_logs_df.empty:
            return _empty_figure(f"{robot_id} Telemetry Timeline")

        sub = tick_logs_df[tick_logs_df["robot_id"] == robot_id]
        if sub.empty:
            return _empty_figure(f"{robot_id} Telemetry Timeline")

        fig = go.Figure()
        fig.add_trace(
            go.Scatter(
                x=sub["tick"],
                y=sub["distance_travelled"],
                mode="lines",
                name="Cumulative Distance",
                line=dict(color=_PRIMARY_BLUE, width=2.5),
            )
        )
        wait_ticks = sub[sub["waiting_event"] == True]  # noqa: E712
        if not wait_ticks.empty:
            fig.add_trace(
                go.Scatter(
                    x=wait_ticks["tick"],
                    y=wait_ticks["distance_travelled"],
                    mode="markers",
                    name="Waiting Event",
                    marker=dict(color=_WARNING_ORANGE, size=7, symbol="square"),
                )
            )
        fig.update_layout(hovermode="x unified")
        return _apply_industrial_layout(
            fig,
            f"{robot_id} Distance & Waiting Timeline",
            "Simulation Tick",
            "Cumulative Distance",
            show_legend=True,
        )

    @staticmethod
    def experiment_metric_vs_robots(
        summary_df: pd.DataFrame,
        metric_prefix: str,
        title: str,
        y_title: str,
        color: str = _PRIMARY_BLUE,
    ) -> go.Figure:
        """Plot mean (+/- std) of an experimental metric across robot counts 1..5."""
        mean_col = f"{metric_prefix}_mean"
        std_col = f"{metric_prefix}_std"
        if summary_df.empty or mean_col not in summary_df.columns:
            return _empty_figure(title, "Run experiments to generate data")

        ordered = summary_df.sort_values("num_robots")
        error_y = (
            dict(type="data", array=ordered[std_col], visible=True, color="#94a3b8")
            if std_col in ordered.columns
            else None
        )
        fig = go.Figure(
            go.Scatter(
                x=ordered["num_robots"],
                y=ordered[mean_col],
                error_y=error_y,
                mode="lines+markers",
                name="Mean (± Std Dev)",
                line=dict(color=color, width=2.5),
                marker=dict(size=9, color=color),
                hovertemplate=f"%{{x}} Robots<br>{y_title}: %{{y:.2f}}<extra></extra>",
            )
        )
        fig.update_xaxes(dtick=1)
        fig.update_layout(hovermode="x unified")
        return _apply_industrial_layout(
            fig, title, "Number of Robots", y_title, show_legend=True
        )

    @staticmethod
    def pathfinding_comparison_chart(secondary_summary: pd.DataFrame) -> go.Figure:
        """Compare BFS vs A* nodes explored and execution time on separate scaled axes."""
        if secondary_summary.empty:
            return _empty_figure("BFS vs A* Pathfinding Comparison")

        fig = make_subplots(specs=[[{"secondary_y": True}]])
        fig.add_trace(
            go.Bar(
                x=secondary_summary["algorithm"],
                y=secondary_summary["nodes_explored_mean"],
                name="Mean Nodes Explored",
                offsetgroup="nodes",
                marker_color=_PRIMARY_BLUE,
                text=[f"{v:.1f}" for v in secondary_summary["nodes_explored_mean"]],
                textposition="outside",
                cliponaxis=False,
                hovertemplate="<b>%{x}</b><br>Nodes Explored: %{y:.1f}<extra></extra>",
            ),
            secondary_y=False,
        )
        fig.add_trace(
            go.Bar(
                x=secondary_summary["algorithm"],
                y=secondary_summary["execution_time_ms_mean"],
                name="Mean Execution Time (ms)",
                offsetgroup="time",
                marker_color=_WARNING_ORANGE,
                text=[f"{v:.1f} ms" for v in secondary_summary["execution_time_ms_mean"]],
                textposition="outside",
                cliponaxis=False,
                hovertemplate="<b>%{x}</b><br>Exec Time: %{y:.2f} ms<extra></extra>",
            ),
            secondary_y=True,
        )
        fig.update_layout(barmode="group")
        _add_bar_headroom(fig, secondary_summary["nodes_explored_mean"], secondary_y=False, min_top=10.0)
        _add_bar_headroom(fig, secondary_summary["execution_time_ms_mean"], secondary_y=True, min_top=10.0)
        _apply_industrial_layout(
            fig,
            "Secondary Experiment: BFS vs A* Efficiency",
            "Pathfinding Algorithm",
            "Nodes Explored",
            show_legend=True,
        )
        fig.update_yaxes(
            title=dict(text="Execution Time (ms)", font=dict(size=11.5, color=_CHARCOAL), standoff=10),
            showgrid=False,
            linecolor=_BORDER_GRAY,
            linewidth=2,
            tickfont=dict(size=10.5, color=_SLATE_GRAY),
            automargin=True,
            secondary_y=True,
        )
        return fig

    @staticmethod
    def strategy_comparison_chart(third_summary: pd.DataFrame) -> go.Figure:
        """Compare First Available vs Nearest Available strategies on separate scaled axes."""
        if third_summary.empty:
            return _empty_figure("Task Allocation Strategy Comparison")

        fig = make_subplots(specs=[[{"secondary_y": True}]])
        fig.add_trace(
            go.Bar(
                x=third_summary["strategy"],
                y=third_summary["total_completion_time_mean"],
                name="Mean Completion Time (ticks)",
                offsetgroup="time",
                marker_color=_PRIMARY_BLUE,
                text=[f"{v:.1f}" for v in third_summary["total_completion_time_mean"]],
                textposition="outside",
                cliponaxis=False,
                hovertemplate="<b>%{x}</b><br>Completion Time: %{y:.1f} ticks<extra></extra>",
            ),
            secondary_y=False,
        )
        fig.add_trace(
            go.Bar(
                x=third_summary["strategy"],
                y=third_summary["total_distance_mean"],
                name="Mean Total Distance (cells)",
                offsetgroup="dist",
                marker_color=_SUCCESS_GREEN,
                text=[f"{v:.0f}" for v in third_summary["total_distance_mean"]],
                textposition="outside",
                cliponaxis=False,
                hovertemplate="<b>%{x}</b><br>Total Distance: %{y:.0f} cells<extra></extra>",
            ),
            secondary_y=True,
        )
        fig.update_layout(barmode="group")
        _add_bar_headroom(fig, third_summary["total_completion_time_mean"], secondary_y=False, min_top=10.0)
        _add_bar_headroom(fig, third_summary["total_distance_mean"], secondary_y=True, min_top=10.0)
        _apply_industrial_layout(
            fig,
            "Third Experiment: Task Allocation Strategies",
            "Task Allocation Strategy",
            "Completion Time (ticks)",
            show_legend=True,
        )
        fig.update_yaxes(
            title=dict(text="Total Distance (cells)", font=dict(size=11.5, color=_CHARCOAL), standoff=10),
            showgrid=False,
            linecolor=_BORDER_GRAY,
            linewidth=2,
            tickfont=dict(size=10.5, color=_SLATE_GRAY),
            automargin=True,
            secondary_y=True,
        )
        return fig
