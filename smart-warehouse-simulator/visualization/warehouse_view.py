"""2D warehouse grid rendering using Matplotlib and Plotly."""

from __future__ import annotations

from pathlib import Path
from typing import Sequence

import matplotlib.pyplot as plt
import numpy as np
import plotly.graph_objects as go
from matplotlib.colors import BoundaryNorm, ListedColormap
from matplotlib.figure import Figure
from matplotlib.lines import Line2D
from matplotlib.patches import Patch

from simulation.engine import SimulationSnapshot
from simulation.robot import Robot, RobotStatus
from simulation.warehouse import CellType, Position, Warehouse


class WarehouseRenderer:
    """Renders the 2D warehouse floor, shelves, products, obstacles, stations, and robots."""

    _CELL_COLORS: dict[CellType, str] = {
        CellType.EMPTY: "#FFFDF8",
        CellType.SHELF: "#2B2A27",
        CellType.PRODUCT: "#1D4ED8",
        CellType.PACKING_STATION: "#15803D",
        CellType.ROBOT: "#FF4D00",
        CellType.PATH: "#FACC15",
        CellType.OBSTACLE: "#111111",
    }

    _CELL_LABELS: dict[CellType, str] = {
        CellType.EMPTY: "Empty",
        CellType.SHELF: "Shelf",
        CellType.PRODUCT: "Product",
        CellType.PACKING_STATION: "Packing Station",
        CellType.ROBOT: "Robot",
        CellType.PATH: "Path",
        CellType.OBSTACLE: "Obstacle",
    }

    _ROBOT_PALETTE: tuple[str, ...] = (
        "#FF4D00",
        "#1D4ED8",
        "#15803D",
        "#D97706",
        "#7C3AED",
        "#DB2777",
        "#0D9488",
        "#B91C1C",
        "#4F46E5",
        "#65A30D",
    )

    @classmethod
    def _robot_color(cls, index: int) -> str:
        """Return a distinct color for a robot by its index."""
        return cls._ROBOT_PALETTE[index % len(cls._ROBOT_PALETTE)]

    @classmethod
    def render_matplotlib(
        cls,
        warehouse: Warehouse,
        *,
        robots: Sequence[Robot] | None = None,
        path: Sequence[Position] | None = None,
        path_color: str = "#f59e0b",
        path_label: str = "Calculated Route",
        title: str | None = None,
        save_path: str | Path | None = None,
        show: bool = False,
        figsize: tuple[float, float] | None = None,
    ) -> Figure:
        """Render the warehouse grid using Matplotlib with optional robots and route overlay."""
        ordered_types = [
            CellType.EMPTY,
            CellType.SHELF,
            CellType.PRODUCT,
            CellType.PACKING_STATION,
            CellType.ROBOT,
            CellType.PATH,
            CellType.OBSTACLE,
        ]
        cmap = ListedColormap([cls._CELL_COLORS[ct] for ct in ordered_types])
        norm = BoundaryNorm(np.arange(-0.5, len(ordered_types) + 0.5, 1), cmap.N)

        fig_w = figsize[0] if figsize else max(7.0, warehouse.width * 0.5)
        fig_h = figsize[1] if figsize else max(5.5, warehouse.height * 0.45)
        fig, ax = plt.subplots(figsize=(fig_w, fig_h), dpi=120)

        ax.imshow(
            warehouse.grid,
            cmap=cmap,
            norm=norm,
            origin="upper",
            aspect="equal",
            interpolation="nearest",
        )

        # Subtle gray grid lines between cells and crisp outer boundaries.
        ax.set_xticks(np.arange(warehouse.width))
        ax.set_yticks(np.arange(warehouse.height))
        ax.set_xticks(np.arange(-0.5, warehouse.width, 1), minor=True)
        ax.set_yticks(np.arange(-0.5, warehouse.height, 1), minor=True)
        ax.grid(which="minor", color="#cbd5e1", linestyle="-", linewidth=0.8)
        ax.tick_params(which="minor", bottom=False, left=False)
        ax.tick_params(axis="both", labelsize=8, colors="#334155")

        for spine in ax.spines.values():
            spine.set_edgecolor("#475569")
            spine.set_linewidth(1.5)

        ax.set_xlabel("Column", fontsize=10, fontweight="medium", color="#1e293b")
        ax.set_ylabel("Row", fontsize=10, fontweight="medium", color="#1e293b")
        ax.set_title(
            title or f"{warehouse.name} ({warehouse.height} x {warehouse.width})",
            fontsize=12,
            fontweight="bold",
            color="#0f172a",
            pad=12,
        )

        # Label packing stations for quick visual orientation.
        for station in warehouse.packing_stations.values():
            r, c = station.position
            ax.text(
                c,
                r,
                "PS",
                ha="center",
                va="center",
                color="#ffffff",
                fontsize=7,
                fontweight="bold",
            )

        legend_types = [
            CellType.EMPTY,
            CellType.SHELF,
            CellType.PRODUCT,
            CellType.PACKING_STATION,
        ]
        if warehouse.obstacles:
            legend_types.append(CellType.OBSTACLE)

        handles: list[Patch | Line2D] = [
            Patch(
                facecolor=cls._CELL_COLORS[ct],
                edgecolor="#94a3b8",
                linewidth=0.8,
                label=cls._CELL_LABELS[ct],
            )
            for ct in legend_types
        ]

        if path:
            route_rows = [p[0] for p in path]
            route_cols = [p[1] for p in path]
            ax.plot(
                route_cols,
                route_rows,
                linestyle="-",
                linewidth=2.5,
                marker="o",
                markersize=5,
                color=path_color,
                alpha=0.9,
                zorder=3,
            )
            handles.append(
                Line2D(
                    [0],
                    [0],
                    color=path_color,
                    linewidth=2.5,
                    marker="o",
                    markersize=5,
                    label=path_label,
                )
            )

        # Plot robots with distinct colors, IDs, positions, destinations, and statuses.
        for idx, robot in enumerate(robots or []):
            color = cls._robot_color(idx)
            r, c = robot.position

            if robot.path:
                path_rows = [r] + [p[0] for p in robot.path]
                path_cols = [c] + [p[1] for p in robot.path]
                ax.plot(
                    path_cols,
                    path_rows,
                    linestyle=":",
                    linewidth=1.5,
                    color=color,
                    alpha=0.75,
                    zorder=3,
                )

            if robot.destination is not None:
                dr, dc = robot.destination
                ax.plot(
                    [c, dc],
                    [r, dr],
                    linestyle="--",
                    linewidth=1.0,
                    color=color,
                    alpha=0.45,
                    zorder=3,
                )
                ax.scatter(
                    [dc],
                    [dr],
                    marker="X",
                    s=90,
                    color=color,
                    edgecolors="#0f172a",
                    linewidths=0.8,
                    zorder=4,
                )

            is_waiting = robot.status == RobotStatus.WAITING
            marker_edge = "#f59e0b" if is_waiting else "#ffffff"
            marker_symbol = "s" if is_waiting else "o"
            ax.scatter(
                [c],
                [r],
                marker=marker_symbol,
                s=150,
                color=color,
                edgecolors=marker_edge,
                linewidths=2.2 if is_waiting else 1.5,
                zorder=5,
            )
            ax.text(
                c,
                r - 0.36,
                f"{robot.robot_id} ({robot.status.value})",
                ha="center",
                va="bottom",
                fontsize=7.5,
                fontweight="bold",
                color="#0f172a",
                bbox=dict(boxstyle="round,pad=0.15", facecolor="#ffffff", edgecolor=color, alpha=0.85),
                zorder=6,
            )

            dest_str = str(robot.destination) if robot.destination is not None else "None"
            handles.append(
                Line2D(
                    [0],
                    [0],
                    marker="o",
                    color="w",
                    markerfacecolor=color,
                    markeredgecolor="#ffffff",
                    markersize=8,
                    label=f"{robot.robot_id} | pos={robot.position} | dest={dest_str} | {robot.status.value}",
                )
            )

        ax.legend(
            handles=handles,
            loc="upper left",
            bbox_to_anchor=(1.02, 1.0),
            frameon=True,
            facecolor="#ffffff",
            edgecolor="#cbd5e1",
            fontsize=8.5,
            title="Legend",
            title_fontsize=9.5,
        )

        fig.tight_layout()

        if save_path is not None:
            out_path = Path(save_path)
            out_path.parent.mkdir(parents=True, exist_ok=True)
            fig.savefig(out_path, bbox_inches="tight", dpi=150)

        if show:
            plt.show()

        return fig

    @classmethod
    def render_grid(
        cls,
        warehouse: Warehouse,
        snapshot: SimulationSnapshot | None = None,
        robots: Sequence[Robot] | None = None,
        path: Sequence[Position] | None = None,
        path_color: str = "#f59e0b",
        path_label: str = "Calculated Route",
    ) -> go.Figure:
        """Build an interactive Plotly figure of the warehouse layout, optional robots, and route."""
        fig = go.Figure()

        ordered_types = [
            CellType.EMPTY,
            CellType.SHELF,
            CellType.PRODUCT,
            CellType.PACKING_STATION,
            CellType.ROBOT,
            CellType.PATH,
            CellType.OBSTACLE,
        ]
        max_val = len(ordered_types) - 1
        colorscale = [
            [idx / max_val, cls._CELL_COLORS[ct]]
            for idx, ct in enumerate(ordered_types)
        ]

        fig.add_trace(
            go.Heatmap(
                z=warehouse.grid,
                colorscale=colorscale,
                zmin=0,
                zmax=max_val,
                showscale=False,
                xgap=2,
                ygap=2,
                hovertemplate="Row: %{y}<br>Col: %{x}<br>Cell Code: %{z}<extra></extra>",
            )
        )

        legend_types = [
            CellType.EMPTY,
            CellType.SHELF,
            CellType.PRODUCT,
            CellType.PACKING_STATION,
        ]
        if warehouse.obstacles:
            legend_types.append(CellType.OBSTACLE)

        for ct in legend_types:
            fig.add_trace(
                go.Scatter(
                    x=[None],
                    y=[None],
                    mode="markers",
                    marker=dict(
                        size=12,
                        symbol="square",
                        color=cls._CELL_COLORS[ct],
                        line=dict(width=1, color="#94a3b8"),
                    ),
                    name=cls._CELL_LABELS[ct],
                    showlegend=True,
                )
            )

        # Distinct shelf markers so shelves are immediately recognizable even at high zoom.
        if warehouse.shelves:
            fig.add_trace(
                go.Scatter(
                    x=[s.position[1] for s in warehouse.shelves.values()],
                    y=[s.position[0] for s in warehouse.shelves.values()],
                    mode="markers",
                    marker=dict(
                        size=11,
                        symbol="square-open",
                        color="#cbd5e1",
                        line=dict(width=1.5, color="#cbd5e1"),
                    ),
                    text=[s.shelf_id for s in warehouse.shelves.values()],
                    name="Shelf Rack",
                    showlegend=False,
                    hovertemplate="<b>Shelf %{text}</b><br>Row: %{y}<br>Col: %{x}<extra></extra>",
                )
            )

        # Distinguish uncollected products on shelves with a crisp diamond badge.
        uncollected_products = [p for p in warehouse.products.values() if not p.collected]
        if uncollected_products:
            fig.add_trace(
                go.Scatter(
                    x=[p.shelf_location[1] for p in uncollected_products],
                    y=[p.shelf_location[0] for p in uncollected_products],
                    mode="markers",
                    marker=dict(
                        size=9,
                        symbol="diamond",
                        color="#93c5fd",
                        line=dict(width=1.2, color="#1e3a8a"),
                    ),
                    text=[p.product_id for p in uncollected_products],
                    name="Available Product",
                    showlegend=True,
                    hovertemplate="<b>Product %{text}</b><br>Row: %{y}<br>Col: %{x}<extra></extra>",
                )
            )

        if warehouse.packing_stations:
            fig.add_trace(
                go.Scatter(
                    x=[s.position[1] for s in warehouse.packing_stations.values()],
                    y=[s.position[0] for s in warehouse.packing_stations.values()],
                    mode="markers+text",
                    marker=dict(
                        size=20,
                        symbol="square",
                        color="rgba(22, 163, 74, 0.25)",
                        line=dict(width=2, color="#15803d"),
                    ),
                    text=["PS" for _ in warehouse.packing_stations.values()],
                    textfont=dict(color="#ffffff", size=10, family="Inter, sans-serif"),
                    showlegend=False,
                    hovertemplate="<b>Packing Station</b><br>Row: %{y}<br>Col: %{x}<extra></extra>",
                )
            )

        collected_products = [p for p in warehouse.products.values() if p.collected]
        if collected_products:
            fig.add_trace(
                go.Scatter(
                    x=[p.shelf_location[1] for p in collected_products],
                    y=[p.shelf_location[0] for p in collected_products],
                    mode="markers",
                    marker=dict(
                        size=10,
                        symbol="diamond",
                        color="#16a34a",
                        line=dict(width=1.5, color="#ffffff"),
                    ),
                    name="Collected Product",
                    showlegend=True,
                    hovertemplate=(
                        "<b>Collected Product</b><br>"
                        "Row: %{y}<br>Col: %{x}<extra></extra>"
                    ),
                )
            )

        if path:
            fig.add_trace(
                go.Scatter(
                    x=[p[1] for p in path],
                    y=[p[0] for p in path],
                    mode="lines+markers",
                    line=dict(color=path_color, width=3),
                    marker=dict(size=8, color=path_color, line=dict(width=1, color="#0f172a")),
                    name=path_label,
                    hovertemplate="Route<br>Row: %{y}<br>Col: %{x}<extra></extra>",
                )
            )

        if robots:
            for idx, robot in enumerate(robots):
                color = cls._robot_color(idx)
                dest_str = str(robot.destination) if robot.destination is not None else "None"
                is_waiting = robot.status == RobotStatus.WAITING

                if robot.path:
                    path_rows = [robot.position[0]] + [p[0] for p in robot.path]
                    path_cols = [robot.position[1]] + [p[1] for p in robot.path]
                    fig.add_trace(
                        go.Scatter(
                            x=path_cols,
                            y=path_rows,
                            mode="lines",
                            line=dict(color=color, width=2, dash="dot"),
                            name=f"{robot.robot_id} Path",
                            showlegend=False,
                            hovertemplate=f"<b>{robot.robot_id} Path</b><br>Row: %{{y}}<br>Col: %{{x}}<extra></extra>",
                        )
                    )

                if robot.destination is not None:
                    fig.add_trace(
                        go.Scatter(
                            x=[robot.destination[1]],
                            y=[robot.destination[0]],
                            mode="markers",
                            marker=dict(size=12, symbol="x", color=color, line=dict(width=1.5, color="#0f172a")),
                            name=f"{robot.robot_id} Dest",
                            showlegend=False,
                            hovertemplate=f"<b>{robot.robot_id} Destination</b><br>Pos: {dest_str}<extra></extra>",
                        )
                    )
                fig.add_trace(
                    go.Scatter(
                        x=[robot.position[1]],
                        y=[robot.position[0]],
                        mode="markers+text",
                        text=[f"{robot.robot_id} [WAIT]" if is_waiting else robot.robot_id],
                        textposition="top center",
                        marker=dict(
                            size=15 if is_waiting else 14,
                            symbol="square" if is_waiting else "circle",
                            color=color,
                            line=dict(
                                width=2.5 if is_waiting else 1.5,
                                color="#f59e0b" if is_waiting else "#ffffff",
                            ),
                        ),
                        name=f"{robot.robot_id} ({robot.status.value})",
                        hovertemplate=(
                            f"<b>{robot.robot_id}</b><br>"
                            f"Position: {robot.position}<br>"
                            f"Destination: {dest_str}<br>"
                            f"Status: {robot.status.value}<br>"
                            f"Wait Steps: {robot.wait_steps}<extra></extra>"
                        ),
                    )
                )
        elif snapshot is not None and snapshot.robot_positions:
            robot_ids = list(snapshot.robot_positions.keys())
            for idx, rid in enumerate(robot_ids):
                pos = snapshot.robot_positions[rid]
                status = snapshot.robot_statuses.get(rid, "unknown")
                color = cls._robot_color(idx)
                fig.add_trace(
                    go.Scatter(
                        x=[pos[1]],
                        y=[pos[0]],
                        mode="markers+text",
                        text=[rid],
                        textposition="top center",
                        marker=dict(size=14, color=color, line=dict(width=1.5, color="#ffffff")),
                        name=f"{rid} ({status})",
                        hovertemplate=(
                            f"<b>{rid}</b><br>Row: {pos[0]}<br>Col: {pos[1]}"
                            f"<br>Status: {status}<extra></extra>"
                        ),
                    )
                )

        fig.update_layout(
            title=dict(
                text=f"{warehouse.name} — {warehouse.height}×{warehouse.width} Grid",
                font=dict(size=15, color="#111111", family="Archivo, sans-serif"),
            ),
            plot_bgcolor="#EAE3D2",
            paper_bgcolor="#FFFDF8",
            font=dict(color="#111111", family="JetBrains Mono, monospace"),
            xaxis=dict(
                title=f"Column (0–{warehouse.width - 1})",
                dtick=1,
                range=[-0.5, warehouse.width - 0.5],
                zeroline=False,
                showline=True,
                linecolor="#111111",
                linewidth=2,
                mirror=True,
            ),
            yaxis=dict(
                title=f"Row (0–{warehouse.height - 1})",
                dtick=1,
                range=[warehouse.height - 0.5, -0.5],
                zeroline=False,
                showline=True,
                linecolor="#111111",
                linewidth=2,
                mirror=True,
                scaleanchor="x",
                scaleratio=1,
            ),
            legend=dict(
                bgcolor="#FFFDF8",
                bordercolor="#111111",
                borderwidth=2,
                font=dict(size=11, color="#111111"),
                itemsizing="constant",
            ),
            margin=dict(l=48, r=20, t=52, b=44),
            height=560,
        )
        return fig


def plot_warehouse(
    warehouse: Warehouse,
    *,
    robots: Sequence[Robot] | None = None,
    path: Sequence[Position] | None = None,
    path_color: str = "#f59e0b",
    path_label: str = "Calculated Route",
    title: str | None = None,
    save_path: str | Path | None = None,
    show: bool = False,
) -> Figure:
    """Convenience wrapper around `WarehouseRenderer.render_matplotlib`."""
    return WarehouseRenderer.render_matplotlib(
        warehouse,
        robots=robots,
        path=path,
        path_color=path_color,
        path_label=path_label,
        title=title,
        save_path=save_path,
        show=show,
    )
