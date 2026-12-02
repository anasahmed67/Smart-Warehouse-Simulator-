"""Unit tests for the Warehouse grid model, product management, random generation, and visualization."""

from pathlib import Path

import matplotlib
import numpy as np
import pytest

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from simulation.warehouse import CellType, PackingStation, Shelf, Warehouse
from visualization.warehouse_view import WarehouseRenderer, plot_warehouse


def test_default_warehouse_generation_15x15() -> None:
    warehouse = Warehouse()
    assert warehouse.width == 15
    assert warehouse.height == 15
    assert warehouse.grid.shape == (15, 15)
    assert np.all(warehouse.grid == CellType.EMPTY)
    cell = warehouse.get_cell((0, 0))
    assert cell.cell_type == CellType.EMPTY
    assert cell.row == 0 and cell.col == 0


def test_different_warehouse_dimensions_and_invalid_dimensions() -> None:
    small = Warehouse(width=8, height=6)
    assert small.width == 8
    assert small.height == 6
    assert small.grid.shape == (6, 8)

    large = Warehouse(width=25, height=20)
    assert large.width == 25
    assert large.height == 20
    assert large.grid.shape == (20, 25)

    with pytest.raises(ValueError):
        Warehouse(width=0, height=5)
    with pytest.raises(ValueError):
        Warehouse(width=5, height=-3)


def test_warehouse_loads_default_config() -> None:
    config_path = Path(__file__).resolve().parent.parent / "data" / "warehouse_config.json"
    warehouse = Warehouse.from_json(config_path)
    assert warehouse.width == 20
    assert warehouse.height == 15
    assert len(warehouse.shelves) == 24
    assert len(warehouse.packing_stations) == 1


def test_shelf_placement_and_overlap_prevention() -> None:
    warehouse = Warehouse(width=10, height=10)
    shelf = warehouse.place_shelf("S1", (2, 3), capacity=15)
    assert shelf.position == (2, 3)
    assert warehouse.grid[2, 3] == CellType.SHELF
    assert warehouse.get_cell((2, 3)).shelf_id == "S1"
    assert warehouse.is_obstacle((2, 3))
    assert not warehouse.is_walkable((2, 3))

    # Prevent overlapping shelves at the same coordinate.
    with pytest.raises(ValueError):
        warehouse.place_shelf("S2", (2, 3))

    # Prevent duplicate shelf IDs.
    with pytest.raises(ValueError):
        warehouse.place_shelf("S1", (2, 4))


def test_packing_station_placement_and_accessibility() -> None:
    warehouse = Warehouse(width=15, height=15)
    station = warehouse.place_packing_station()
    assert station.position == (7, 7)
    assert warehouse.grid[7, 7] == CellType.PACKING_STATION
    assert warehouse.get_cell((7, 7)).station_id == "PS-1"
    assert warehouse.is_walkable((7, 7))
    assert warehouse.is_accessible((7, 7))

    # Prevent placing a shelf on top of the packing station.
    with pytest.raises(ValueError):
        warehouse.place_shelf("S1", (7, 7))

    # Prevent placing an inaccessible packing station surrounded by shelves.
    blocked = Warehouse(
        width=5,
        height=5,
        shelves=[
            Shelf("S1", (1, 2)),
            Shelf("S2", (3, 2)),
            Shelf("S3", (2, 1)),
            Shelf("S4", (2, 3)),
        ],
    )
    with pytest.raises(ValueError):
        blocked.place_packing_station("PS-BLOCKED", (2, 2), require_accessible=True)


def test_product_placement_management_and_inaccessible_rejection() -> None:
    warehouse = Warehouse(width=7, height=7)
    warehouse.place_packing_station("PS-1", (3, 3))
    warehouse.place_shelf("S-1", (1, 1))

    product = warehouse.place_product("P-101", (1, 1), assigned_task_id="T-1")
    assert product.product_id == "P-101"
    assert product.shelf_location == (1, 1)
    assert product.collected is False
    assert product.assigned_task_id == "T-1"
    assert warehouse.grid[1, 1] == CellType.PRODUCT
    assert warehouse.get_cell((1, 1)).product_id == "P-101"
    assert warehouse.is_obstacle((1, 1))

    # Collecting product marks it collected and reverts cell back to SHELF.
    warehouse.collect_product("P-101")
    assert product.collected is True
    assert warehouse.grid[1, 1] == CellType.SHELF
    assert warehouse.get_cell((1, 1)).product_id is None

    # Cannot place product on empty floor without a shelf.
    with pytest.raises(ValueError):
        warehouse.place_product("P-NO-SHELF", (0, 0))

    # Cannot place product on an inaccessible shelf (sealed off from packing station).
    warehouse.place_shelf("S-WALL-1", (0, 5))
    warehouse.place_shelf("S-WALL-2", (1, 4))
    warehouse.place_shelf("S-WALL-3", (1, 6))
    warehouse.place_shelf("S-WALL-4", (2, 5))
    # Corner (0, 6) is sealed off by (0, 5) and (1, 6); place a shelf there.
    warehouse.place_shelf("S-SEALED", (0, 6))
    with pytest.raises(ValueError):
        warehouse.place_product("P-BLOCKED", (0, 6))


def test_invalid_positions_and_grid_boundaries() -> None:
    warehouse = Warehouse(
        width=5,
        height=5,
        shelves=[Shelf("S1", (1, 1))],
        packing_stations=[PackingStation("PS1", (4, 2))],
        obstacles=[(2, 2)],
    )
    assert warehouse.is_within_bounds((0, 0))
    assert warehouse.validate_position((4, 4))
    assert not warehouse.is_within_bounds((-1, 0))
    assert not warehouse.is_within_bounds((5, 0))
    assert not warehouse.validate_position((0, 5))
    assert not warehouse.is_obstacle((-1, 0))
    assert not warehouse.is_walkable((5, 5))

    with pytest.raises(ValueError):
        warehouse.get_cell((5, 0))
    with pytest.raises(ValueError):
        warehouse.place_shelf("S-OOB", (-1, 2))

    # Corner neighbors must respect grid boundaries.
    top_left_neighbors = warehouse.get_neighbors((0, 0))
    assert set(top_left_neighbors) == {(0, 1), (1, 0)}

    bottom_right_neighbors = warehouse.get_neighbors((4, 4))
    assert set(bottom_right_neighbors) == {(3, 4), (4, 3)}

    assert warehouse.is_walkable((1, 1), allow_goal=(1, 1))
    assert not warehouse.is_walkable((2, 2))
    assert warehouse.is_walkable((4, 2))


def test_random_warehouse_generation() -> None:
    warehouse = Warehouse.generate_random(
        width=15,
        height=15,
        num_shelves=25,
        num_products=12,
        seed=42,
    )
    assert warehouse.width == 15
    assert warehouse.height == 15
    assert len(warehouse.packing_stations) == 1
    station = next(iter(warehouse.packing_stations.values()))
    assert station.position == (7, 7)
    assert warehouse.is_accessible(station.position)
    assert len(warehouse.shelves) == 25
    assert len(warehouse.products) == 12

    for product in warehouse.products.values():
        assert warehouse.grid[product.shelf_location[0], product.shelf_location[1]] == CellType.PRODUCT
        assert warehouse.is_accessible(product.shelf_location, from_pos=station.position)


def test_warehouse_reset() -> None:
    warehouse = Warehouse.generate_random(width=10, height=10, num_shelves=8, num_products=4, seed=7)
    first_product = next(iter(warehouse.products.values()))
    warehouse.collect_product(first_product.product_id)
    assert first_product.collected is True

    # Reset keeping layout restores products.
    warehouse.reset(keep_layout=True)
    assert len(warehouse.shelves) == 8
    assert len(warehouse.packing_stations) == 1
    assert first_product.collected is False
    assert warehouse.grid[first_product.shelf_location[0], first_product.shelf_location[1]] == CellType.PRODUCT

    # Full reset clears everything.
    warehouse.reset(keep_layout=False)
    assert len(warehouse.shelves) == 0
    assert len(warehouse.products) == 0
    assert len(warehouse.packing_stations) == 0
    assert np.all(warehouse.grid == CellType.EMPTY)


def test_warehouse_visualization_matches_underlying_data(tmp_path: Path) -> None:
    warehouse = Warehouse.generate_random(width=15, height=15, num_shelves=18, num_products=8, seed=123)
    out_file = tmp_path / "warehouse_preview.png"

    fig = plot_warehouse(warehouse, save_path=out_file, show=False)
    assert out_file.exists()
    assert out_file.stat().st_size > 0
    ax = fig.axes[0]
    rendered_array = ax.images[0].get_array()
    assert np.array_equal(rendered_array, warehouse.grid)
    plt.close(fig)

    plotly_fig = WarehouseRenderer.render_grid(warehouse)
    heatmap = plotly_fig.data[0]
    assert np.array_equal(heatmap.z, warehouse.grid)
