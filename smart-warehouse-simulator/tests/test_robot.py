"""Unit tests for Robot initialization, movement rules, state transitions, and tick tracking."""

from pathlib import Path

import matplotlib
import pytest

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from simulation.robot import Robot, RobotStatus
from simulation.warehouse import CellType, Warehouse
from visualization.warehouse_view import WarehouseRenderer, plot_warehouse


def test_robot_initialization() -> None:
    robot = Robot(robot_id="R-1", position=(0, 0))
    assert robot.robot_id == "R-1"
    assert robot.position == (0, 0)
    assert robot.destination is None
    assert len(robot.path) == 0
    assert robot.status == RobotStatus.IDLE
    assert robot.current_task_id is None
    assert robot.assigned_task is None
    assert robot.distance_travelled == 0
    assert robot.steps_moved == 0
    assert robot.tasks_completed == 0
    assert robot.total_active_time == 0
    assert robot.total_idle_time == 0
    assert robot.products_collected == 0
    assert robot.ticks_elapsed == 0
    assert robot.is_available


def test_robot_valid_movement_and_distance_tracking() -> None:
    warehouse = Warehouse(width=5, height=5)
    robot = Robot(robot_id="R-1", position=(2, 2))
    robot.assign_destination((2, 4), task_id="T-1", status=RobotStatus.MOVING_TO_PRODUCT)
    robot.set_path([(2, 2), (2, 3), (2, 4)])

    assert robot.peek_next_position() == (2, 3)
    assert robot.move(warehouse) is True
    assert robot.position == (2, 3)
    assert robot.distance_travelled == 1
    assert robot.ticks_elapsed == 1
    assert robot.total_active_time == 1

    assert robot.move(warehouse) is True
    assert robot.position == (2, 4)
    assert robot.distance_travelled == 2
    assert robot.ticks_elapsed == 2
    assert robot.peek_next_position() is None

    # Vertical movement via explicit target
    assert robot.move(warehouse, next_pos=(1, 4)) is True
    assert robot.position == (1, 4)
    assert robot.distance_travelled == 3
    assert robot.ticks_elapsed == 3


def test_robot_invalid_diagonal_and_multicell_movement() -> None:
    warehouse = Warehouse(width=5, height=5)
    robot = Robot(robot_id="R-1", position=(2, 2))

    # Diagonal move rejected
    assert robot.move(warehouse, next_pos=(3, 3)) is False
    assert robot.position == (2, 2)
    assert robot.distance_travelled == 0

    # Multi-cell jump rejected
    assert robot.move(warehouse, next_pos=(2, 4)) is False
    assert robot.position == (2, 2)
    assert robot.distance_travelled == 0

    # Same cell (zero step) rejected
    assert robot.move(warehouse, next_pos=(2, 2)) is False
    assert robot.position == (2, 2)

    # Empty path move returns False
    assert robot.move(warehouse) is False
    assert robot.position == (2, 2)


def test_robot_boundary_restrictions() -> None:
    warehouse = Warehouse(width=5, height=5)

    top_left = Robot(robot_id="R-1", position=(0, 0))
    assert top_left.move(warehouse, next_pos=(-1, 0)) is False
    assert top_left.move(warehouse, next_pos=(0, -1)) is False
    assert top_left.position == (0, 0)
    assert top_left.distance_travelled == 0

    bottom_right = Robot(robot_id="R-2", position=(4, 4))
    assert bottom_right.move(warehouse, next_pos=(5, 4)) is False
    assert bottom_right.move(warehouse, next_pos=(4, 5)) is False
    assert bottom_right.position == (4, 4)
    assert bottom_right.distance_travelled == 0


def test_robot_shelf_restrictions() -> None:
    warehouse = Warehouse(width=5, height=5)
    warehouse.place_packing_station("PS-1", (4, 4))
    warehouse.place_shelf("S-1", (1, 2))
    warehouse.place_product("P-1", (1, 2))

    robot = Robot(robot_id="R-1", position=(1, 1))
    # Cannot move into a shelf or product cell
    assert robot.move(warehouse, next_pos=(1, 2)) is False
    assert robot.position == (1, 1)
    assert robot.distance_travelled == 0

    # Can still move to an adjacent walkable cell
    assert robot.move(warehouse, next_pos=(2, 1)) is True
    assert robot.position == (2, 1)
    assert robot.distance_travelled == 1


def test_robot_state_transitions_and_tick_tracking() -> None:
    warehouse = Warehouse(width=5, height=5)
    warehouse.place_packing_station("PS-1", (2, 2))
    warehouse.place_shelf("S-1", (0, 2))
    warehouse.place_product("P-1", (0, 2))

    robot = Robot(robot_id="R-1", position=(0, 0), collection_ticks=2, delivery_ticks=2)
    robot.record_idle()
    assert robot.status == RobotStatus.IDLE
    assert robot.total_idle_time == 1
    assert robot.ticks_elapsed == 1

    # Move to adjacent cell of product
    robot.assign_destination((0, 1), task_id="T-1", status=RobotStatus.MOVING_TO_PRODUCT)
    robot.set_path([(0, 0), (0, 1)])
    assert robot.status == RobotStatus.MOVING_TO_PRODUCT
    assert robot.move(warehouse) is True
    assert robot.position == (0, 1)

    # Collect product over 2 discrete ticks
    assert robot.collect_product(warehouse=warehouse, product_id="P-1") is False
    assert robot.status == RobotStatus.COLLECTING
    assert robot.products_collected == 0
    assert robot.collect_product(warehouse=warehouse, product_id="P-1") is True
    assert robot.products_collected == 1
    assert warehouse.products["P-1"].collected is True
    assert warehouse.grid[0, 2] == CellType.SHELF

    # Move to packing station
    robot.assign_destination((2, 2), task_id="T-1", status=RobotStatus.MOVING_TO_PACKING)
    robot.set_path([(0, 1), (1, 1), (2, 1), (2, 2)])
    while robot.peek_next_position() is not None:
        assert robot.move(warehouse) is True
    assert robot.position == (2, 2)

    # Deliver product over 2 discrete ticks
    assert robot.deliver_product() is False
    assert robot.status == RobotStatus.DELIVERING
    assert robot.deliver_product() is True
    assert robot.status == RobotStatus.COMPLETED
    assert robot.tasks_completed == 1
    assert robot.current_task_id is None
    assert robot.destination is None

    # Waiting state
    robot.record_wait()
    assert robot.status == RobotStatus.WAITING
    assert robot.wait_steps == 1

    # Reset restores initial state
    robot.reset()
    assert robot.position == (0, 0)
    assert robot.status == RobotStatus.IDLE
    assert robot.distance_travelled == 0
    assert robot.tasks_completed == 0
    assert robot.products_collected == 0
    assert robot.ticks_elapsed == 0


def test_robot_path_stepping_compatibility() -> None:
    robot = Robot(robot_id="R-1", position=(0, 0))
    assert robot.is_available

    robot.status = RobotStatus.MOVING_TO_PICKUP
    robot.set_path([(0, 0), (0, 1), (0, 2)])
    assert robot.peek_next_position() == (0, 1)

    pos1 = robot.step_along_path()
    assert pos1 == (0, 1)
    assert robot.position == (0, 1)
    assert robot.steps_moved == 1

    pos2 = robot.step_along_path()
    assert pos2 == (0, 2)
    assert robot.peek_next_position() is None


def test_robot_step_without_path_raises() -> None:
    robot = Robot(robot_id="R-1", position=(0, 0))
    with pytest.raises(RuntimeError):
        robot.step_along_path()


def test_robot_visualization(tmp_path: Path) -> None:
    warehouse = Warehouse.generate_random(width=10, height=10, num_shelves=8, num_products=4, seed=42)
    robot = Robot(robot_id="R-1", position=(1, 1))
    robot.assign_destination((5, 5), task_id="T-1", status=RobotStatus.MOVING_TO_PRODUCT)
    robot.set_path([(1, 1), (1, 2), (2, 2)])

    out_file = tmp_path / "robot_view.png"
    fig = plot_warehouse(warehouse, robots=[robot], save_path=out_file, show=False)
    assert out_file.exists()
    assert out_file.stat().st_size > 0
    plt.close(fig)

    plotly_fig = WarehouseRenderer.render_grid(warehouse, robots=[robot])
    assert any("R-1" in (trace.name or "") for trace in plotly_fig.data)
