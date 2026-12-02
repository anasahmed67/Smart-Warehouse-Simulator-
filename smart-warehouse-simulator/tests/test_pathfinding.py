"""Unit tests for A* and BFS pathfinding, comparison, robot integration, and route visualization."""

from __future__ import annotations

from pathlib import Path

import matplotlib
import pytest

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from algorithms.astar import AStarPathfinder, PathfindingResult
from algorithms.bfs import BFSPathfinder
from analytics.comparison import PathfindingComparison, compare_pathfinding
from simulation.robot import Robot, RobotStatus
from simulation.warehouse import PackingStation, Position, Shelf, Warehouse
from visualization.warehouse_view import WarehouseRenderer, plot_warehouse


def _assert_valid_path(
    warehouse: Warehouse,
    path: list[Position],
    start: Position,
    goal: Position,
) -> None:
    """Verify path endpoints, bounds, walkability, and 4-directional continuity."""
    assert path, "Expected non-empty path"
    assert path[0] == start
    assert path[-1] == goal
    for idx, pos in enumerate(path):
        assert warehouse.is_within_bounds(pos)
        if idx > 0:
            assert warehouse.is_walkable(pos, allow_goal=goal)
            prev = path[idx - 1]
            assert abs(pos[0] - prev[0]) + abs(pos[1] - prev[1]) == 1


@pytest.mark.parametrize("pathfinder_cls", [BFSPathfinder, AStarPathfinder])
def test_simple_path_on_open_grid(pathfinder_cls: type[BFSPathfinder | AStarPathfinder]) -> None:
    warehouse = Warehouse(width=6, height=6)
    pf = pathfinder_cls()
    start, goal = (0, 0), (3, 4)

    result = pf.find_path_with_metrics(warehouse, start, goal)

    assert isinstance(result, PathfindingResult)
    assert result.path_found is True
    assert result.path_length == 7  # |3-0| + |4-0|
    assert result.nodes_explored >= 1
    assert result.execution_time >= 0.0
    assert pf.last_nodes_explored == result.nodes_explored
    assert pf.last_execution_time == result.execution_time
    _assert_valid_path(warehouse, result.path, start, goal)


def test_astar_and_bfs_find_shortest_path_around_obstacles() -> None:
    warehouse = Warehouse(
        width=5,
        height=5,
        obstacles=[(1, 0), (1, 1), (1, 2), (1, 3)],
    )
    astar = AStarPathfinder()
    bfs = BFSPathfinder()

    path_astar = astar.find_path(warehouse, (0, 0), (2, 0))
    path_bfs = bfs.find_path(warehouse, (0, 0), (2, 0))

    _assert_valid_path(warehouse, path_astar, (0, 0), (2, 0))
    _assert_valid_path(warehouse, path_bfs, (0, 0), (2, 0))
    assert len(path_astar) == len(path_bfs)
    # Must go around column 4: (0,0)->...->(0,4)->(1,4)->(2,4)->...->(2,0) = 10 steps, 11 cells
    assert len(path_astar) - 1 == 10
    assert all((1, c) not in path_astar for c in range(4))


def test_pathfinding_returns_empty_when_unreachable() -> None:
    warehouse = Warehouse(
        width=3,
        height=3,
        obstacles=[(0, 1), (1, 0), (1, 1)],
    )
    astar = AStarPathfinder()
    bfs = BFSPathfinder()

    res_astar = astar.find_path_with_metrics(warehouse, (0, 0), (2, 2))
    res_bfs = bfs.find_path_with_metrics(warehouse, (0, 0), (2, 2))

    assert res_astar.path == []
    assert res_astar.path_found is False
    assert res_astar.path_length == 0
    assert res_astar.nodes_explored > 0
    assert res_astar.execution_time >= 0.0

    assert res_bfs.path == []
    assert res_bfs.path_found is False
    assert res_bfs.path_length == 0
    assert res_bfs.nodes_explored > 0
    assert res_bfs.execution_time >= 0.0


@pytest.mark.parametrize("pathfinder_cls", [BFSPathfinder, AStarPathfinder])
def test_start_equals_destination(pathfinder_cls: type[BFSPathfinder | AStarPathfinder]) -> None:
    warehouse = Warehouse(width=4, height=4)
    pf = pathfinder_cls()
    result = pf.find_path_with_metrics(warehouse, (2, 2), (2, 2))

    assert result.path == [(2, 2)]
    assert result.path_found is True
    assert result.path_length == 0
    assert result.nodes_explored == 1
    assert result.execution_time >= 0.0


@pytest.mark.parametrize("pathfinder_cls", [BFSPathfinder, AStarPathfinder])
def test_out_of_bounds_raises_value_error(pathfinder_cls: type[BFSPathfinder | AStarPathfinder]) -> None:
    warehouse = Warehouse(width=4, height=4)
    pf = pathfinder_cls()
    with pytest.raises(ValueError):
        pf.find_path(warehouse, (-1, 0), (2, 2))
    with pytest.raises(ValueError):
        pf.find_path(warehouse, (0, 0), (4, 4))


def test_different_warehouse_layouts_shelves_and_packing_station() -> None:
    shelf_coords = [(1, 2), (2, 2), (3, 2), (1, 4), (2, 4), (3, 4)]
    warehouse = Warehouse(
        width=7,
        height=7,
        shelves=[Shelf(shelf_id=f"S-{i}", position=pos) for i, pos in enumerate(shelf_coords)],
        packing_stations=[PackingStation(station_id="PS-1", position=(6, 6))],
        obstacles=[(4, 3), (5, 3)],
    )
    warehouse.place_product("P-1", (2, 2))

    bfs = BFSPathfinder()
    astar = AStarPathfinder()

    # Route from start to product shelf, then from product shelf to packing station
    to_shelf_bfs = bfs.find_path(warehouse, (0, 0), (2, 2))
    to_shelf_astar = astar.find_path(warehouse, (0, 0), (2, 2))
    _assert_valid_path(warehouse, to_shelf_bfs, (0, 0), (2, 2))
    _assert_valid_path(warehouse, to_shelf_astar, (0, 0), (2, 2))
    assert len(to_shelf_bfs) == len(to_shelf_astar)

    to_ps_bfs = bfs.find_path(warehouse, (2, 2), (6, 6))
    to_ps_astar = astar.find_path(warehouse, (2, 2), (6, 6))
    _assert_valid_path(warehouse, to_ps_bfs, (2, 2), (6, 6))
    _assert_valid_path(warehouse, to_ps_astar, (2, 2), (6, 6))
    assert len(to_ps_bfs) == len(to_ps_astar)


def test_compare_pathfinding_returns_both_algorithm_metrics() -> None:
    warehouse = Warehouse(
        width=8,
        height=8,
        obstacles=[(2, 1), (2, 2), (2, 3), (2, 4), (2, 5)],
    )
    comparison = compare_pathfinding(warehouse, (0, 0), (6, 6))

    assert isinstance(comparison, PathfindingComparison)
    assert comparison.bfs.path_found is True
    assert comparison.astar.path_found is True
    assert comparison.bfs.path_length == comparison.astar.path_length
    assert comparison.bfs.nodes_explored >= comparison.astar.nodes_explored
    assert comparison.bfs.execution_time >= 0.0
    assert comparison.astar.execution_time >= 0.0

    summary = comparison.to_dict()
    assert set(summary.keys()) == {"bfs", "astar"}
    for key in ("bfs", "astar"):
        assert set(summary[key].keys()) == {
            "path_length",
            "execution_time",
            "nodes_explored",
            "path_found",
            "path",
        }


def test_robot_request_path_integration() -> None:
    warehouse = Warehouse(
        width=6,
        height=6,
        shelves=[Shelf(shelf_id="S-1", position=(2, 3))],
        obstacles=[(1, 1), (1, 2), (1, 3)],
    )
    robot = Robot(robot_id="R-1", position=(0, 0))

    with pytest.raises(ValueError):
        robot.request_path(warehouse)

    robot.assign_destination((2, 3), task_id="T-1", status=RobotStatus.MOVING_TO_PRODUCT)
    planned = robot.request_path(warehouse, pathfinder=BFSPathfinder())
    _assert_valid_path(warehouse, planned, (0, 0), (2, 3))
    assert list(robot.path) == planned[1:]

    # Robot can follow the requested path all the way to the shelf destination
    while robot.peek_next_position() is not None:
        assert robot.move(warehouse, allow_goal=robot.destination) is True
    assert robot.position == (2, 3)

    # Default pathfinder (A*) also works with explicit destination argument
    planned_back = robot.request_path(warehouse, destination=(5, 5))
    _assert_valid_path(warehouse, planned_back, (2, 3), (5, 5))
    assert len(planned_back) == len(BFSPathfinder().find_path(warehouse, (2, 3), (5, 5)))


def test_warehouse_view_renders_optional_route(tmp_path: Path) -> None:
    warehouse = Warehouse(width=5, height=5, obstacles=[(1, 1), (1, 2)])
    route = AStarPathfinder().find_path(warehouse, (0, 0), (3, 3))
    out_file = tmp_path / "route_view.png"

    fig = plot_warehouse(warehouse, path=route, path_color="#f59e0b", save_path=out_file, show=False)
    assert out_file.exists()
    plt.close(fig)

    plotly_fig = WarehouseRenderer.render_grid(warehouse, path=route, path_color="#f59e0b")
    assert any(trace.name == "Calculated Route" for trace in plotly_fig.data)
