"""Warehouse grid representation, layout loading, and spatial queries."""

from __future__ import annotations

import json
import random
from collections import deque
from dataclasses import dataclass
from enum import IntEnum
from pathlib import Path
from typing import TypeAlias

import numpy as np

Position: TypeAlias = tuple[int, int]  # (row, col)


class CellType(IntEnum):
    """Cell types in the 2D warehouse grid."""

    EMPTY = 0
    SHELF = 1
    PRODUCT = 2
    PACKING_STATION = 3
    ROBOT = 4
    PATH = 5
    OBSTACLE = 6


@dataclass
class GridCell:
    """Structured representation of a single cell in the warehouse grid."""

    row: int
    col: int
    cell_type: CellType = CellType.EMPTY
    shelf_id: str | None = None
    product_id: str | None = None
    station_id: str | None = None
    robot_id: str | None = None


@dataclass(frozen=True)
class Shelf:
    """Represents a storage shelf at a fixed grid coordinate."""

    shelf_id: str
    position: Position
    capacity: int = 20


@dataclass
class Product:
    """Represents a product stored at a designated shelf location."""

    product_id: str
    shelf_location: Position
    collected: bool = False
    delivered: bool = False
    assigned_task_id: str | None = None


@dataclass(frozen=True)
class PackingStation:
    """Represents a central packing/dropoff station."""

    station_id: str
    position: Position


class Warehouse:
    """2D grid model of the warehouse floor, shelves, products, obstacles, and packing stations."""

    def __init__(
        self,
        width: int = 15,
        height: int = 15,
        shelves: list[Shelf] | None = None,
        packing_stations: list[PackingStation] | None = None,
        obstacles: list[Position] | None = None,
        products: list[Product] | None = None,
        name: str = "Warehouse",
    ) -> None:
        if width <= 0 or height <= 0:
            raise ValueError(f"Warehouse dimensions must be positive, got ({width}, {height}).")

        self.name = name
        self.width = width
        self.height = height
        self.grid: np.ndarray = np.full((height, width), CellType.EMPTY, dtype=np.int8)
        self.cells: list[list[GridCell]] = []

        self.shelves: dict[str, Shelf] = {}
        self.products: dict[str, Product] = {}
        self.packing_stations: dict[str, PackingStation] = {}
        self.obstacles: set[Position] = set()

        self._init_cells()

        for pos in obstacles or []:
            self.place_obstacle(pos)

        for shelf in shelves or []:
            self.place_shelf(shelf.shelf_id, shelf.position, capacity=shelf.capacity)

        for station in packing_stations or []:
            self.place_packing_station(
                station.station_id,
                station.position,
                require_accessible=False,
            )

        for product in products or []:
            self.place_product(
                product.product_id,
                product.shelf_location,
                assigned_task_id=product.assigned_task_id,
                collected=product.collected,
                delivered=product.delivered,
            )

    def _init_cells(self) -> None:
        """Initialize the structured 2D cell matrix to EMPTY."""
        self.grid.fill(CellType.EMPTY)
        self.cells = [
            [GridCell(row=r, col=c) for c in range(self.width)]
            for r in range(self.height)
        ]

    @classmethod
    def from_json(cls, config_path: str | Path) -> Warehouse:
        """Load a Warehouse instance from a JSON configuration file."""
        path = Path(config_path)
        if not path.exists():
            raise FileNotFoundError(f"Warehouse config not found: {path}")

        with path.open("r", encoding="utf-8") as fh:
            data = json.load(fh)

        shelves = [
            Shelf(
                shelf_id=item["id"],
                position=(int(item["row"]), int(item["col"])),
                capacity=int(item.get("capacity", 20)),
            )
            for item in data.get("shelves", [])
        ]
        stations = [
            PackingStation(
                station_id=item["id"],
                position=(int(item["row"]), int(item["col"])),
            )
            for item in data.get("packing_stations", [])
        ]
        obstacles = [
            (int(item["row"]), int(item["col"])) for item in data.get("obstacles", [])
        ]
        products = [
            Product(
                product_id=item["id"],
                shelf_location=(int(item["row"]), int(item["col"])),
                collected=bool(item.get("collected", False)),
                delivered=bool(item.get("delivered", False)),
                assigned_task_id=item.get("assigned_task_id"),
            )
            for item in data.get("products", [])
        ]

        return cls(
            width=int(data.get("grid_width", 15)),
            height=int(data.get("grid_height", 15)),
            shelves=shelves,
            packing_stations=stations,
            obstacles=obstacles,
            products=products,
            name=str(data.get("warehouse_name", "Warehouse")),
        )

    @classmethod
    def generate_random(
        cls,
        width: int = 15,
        height: int = 15,
        num_shelves: int = 20,
        num_products: int = 10,
        seed: int | None = None,
        name: str = "Random Warehouse",
    ) -> Warehouse:
        """Generate a randomized warehouse with a central packing station, shelves, and products."""
        if width < 3 or height < 3:
            raise ValueError(
                f"Random warehouse requires at least 3x3 dimensions, got ({width}, {height})."
            )
        if num_shelves < 0 or num_products < 0:
            raise ValueError("num_shelves and num_products must be non-negative.")
        if num_products > num_shelves:
            raise ValueError(
                f"num_products ({num_products}) cannot exceed num_shelves ({num_shelves})."
            )

        rng = random.Random(seed)
        warehouse = cls(width=width, height=height, name=name)

        center = (height // 2, width // 2)
        station = warehouse.place_packing_station("PS-1", center, require_accessible=True)

        candidates = [
            (r, c)
            for r in range(height)
            for c in range(width)
            if (r, c) != station.position
        ]
        rng.shuffle(candidates)

        placed_shelves: list[Shelf] = []
        for pos in candidates:
            if len(placed_shelves) >= num_shelves:
                break
            shelf_id = f"S-{len(placed_shelves) + 1}"
            warehouse._set_cell(pos, CellType.SHELF, shelf_id=shelf_id)

            # Ensure packing station and all placed shelves remain accessible in a single BFS.
            if cls._all_shelves_accessible(warehouse, station.position, placed_shelves, pos):
                shelf = Shelf(shelf_id=shelf_id, position=pos)
                warehouse.shelves[shelf_id] = shelf
                placed_shelves.append(shelf)
                continue

            # Revert if placement blocks accessibility.
            warehouse._set_cell(pos, CellType.EMPTY)

        if len(placed_shelves) < num_shelves:
            raise ValueError(
                f"Could only place {len(placed_shelves)} accessible shelves out of {num_shelves}."
            )

        product_shelves = rng.sample(placed_shelves, k=num_products)
        for idx, shelf in enumerate(product_shelves, start=1):
            warehouse.place_product(f"P-{idx}", shelf.position)

        return warehouse

    @staticmethod
    def _all_shelves_accessible(
        warehouse: Warehouse,
        station_pos: Position,
        placed_shelves: list[Shelf],
        new_pos: Position,
    ) -> bool:
        """Check in a single BFS that `station_pos` can reach `new_pos` and all `placed_shelves`."""
        neighbors = warehouse.get_neighbors(station_pos)
        if not neighbors:
            return False

        targets = {s.position for s in placed_shelves}
        targets.add(new_pos)
        remaining = len(targets)

        visited: set[Position] = {station_pos}
        queue: deque[Position] = deque([station_pos])
        cells = warehouse.cells
        height = warehouse.height
        width = warehouse.width

        while queue:
            r, c = queue.popleft()
            for nr, nc in ((r - 1, c), (r + 1, c), (r, c - 1), (r, c + 1)):
                if not (0 <= nr < height and 0 <= nc < width):
                    continue
                npos = (nr, nc)
                if npos in targets:
                    if npos not in visited:
                        visited.add(npos)
                        remaining -= 1
                        if remaining == 0:
                            return True
                    continue
                ct = cells[nr][nc].cell_type
                if (ct == CellType.EMPTY or ct == CellType.PACKING_STATION or ct == CellType.PATH) and npos not in visited:
                    visited.add(npos)
                    queue.append(npos)
        return remaining == 0

    def _set_cell(
        self,
        pos: Position,
        cell_type: CellType,
        *,
        shelf_id: str | None = None,
        product_id: str | None = None,
        station_id: str | None = None,
        robot_id: str | None = None,
    ) -> None:
        """Update both the numeric grid and structured GridCell at `pos`."""
        row, col = pos
        self.grid[row, col] = cell_type
        cell = self.cells[row][col]
        cell.cell_type = cell_type
        cell.shelf_id = shelf_id
        cell.product_id = product_id
        cell.station_id = station_id
        cell.robot_id = robot_id

    def _validate_position(self, pos: Position) -> None:
        """Raise ValueError if position is outside grid bounds."""
        if not self.is_within_bounds(pos):
            raise ValueError(
                f"Position {pos} is out of bounds for grid ({self.height}, {self.width})."
            )

    def _ensure_empty_cell(self, pos: Position) -> None:
        """Raise ValueError if `pos` is out of bounds or already occupied."""
        self._validate_position(pos)
        if self.grid[pos[0], pos[1]] != CellType.EMPTY:
            raise ValueError(
                f"Position {pos} is already occupied by {CellType(self.grid[pos[0], pos[1]]).name}."
            )

    def is_within_bounds(self, pos: Position) -> bool:
        """Return True if (row, col) lies within the warehouse grid."""
        row, col = pos
        return 0 <= row < self.height and 0 <= col < self.width

    def validate_position(self, pos: Position) -> bool:
        """Return True if `pos` is a valid coordinate within the warehouse grid."""
        return self.is_within_bounds(pos)

    def get_cell(self, pos: Position) -> GridCell:
        """Return the structured GridCell at `pos`."""
        self._validate_position(pos)
        return self.cells[pos[0]][pos[1]]

    def place_obstacle(self, pos: Position) -> None:
        """Place an obstacle at `pos`, preventing overlaps."""
        self._ensure_empty_cell(pos)
        self._set_cell(pos, CellType.OBSTACLE)
        self.obstacles.add(pos)

    def place_shelf(self, shelf_id: str, position: Position, capacity: int = 20) -> Shelf:
        """Place a non-overlapping shelf at `position`."""
        self._ensure_empty_cell(position)
        if shelf_id in self.shelves:
            raise ValueError(f"Duplicate shelf_id: {shelf_id}")

        shelf = Shelf(shelf_id=shelf_id, position=position, capacity=capacity)
        self._set_cell(position, CellType.SHELF, shelf_id=shelf_id)
        self.shelves[shelf_id] = shelf
        return shelf

    def place_packing_station(
        self,
        station_id: str = "PS-1",
        position: Position | None = None,
        require_accessible: bool = True,
    ) -> PackingStation:
        """Place a packing station (central by default) and verify accessibility."""
        target = position if position is not None else (self.height // 2, self.width // 2)
        self._ensure_empty_cell(target)
        if station_id in self.packing_stations:
            raise ValueError(f"Duplicate station_id: {station_id}")

        if require_accessible and (self.width > 1 or self.height > 1):
            if not self.get_neighbors(target):
                raise ValueError(f"Packing station at {target} is not accessible (no walkable neighbors).")

        station = PackingStation(station_id=station_id, position=target)
        self._set_cell(target, CellType.PACKING_STATION, station_id=station_id)
        self.packing_stations[station_id] = station
        return station

    def place_product(
        self,
        product_id: str,
        shelf_location: Position,
        assigned_task_id: str | None = None,
        collected: bool = False,
        delivered: bool = False,
    ) -> Product:
        """Place a product on an accessible shelf at `shelf_location`."""
        self._validate_position(shelf_location)
        if product_id in self.products:
            raise ValueError(f"Duplicate product_id: {product_id}")

        cell = self.get_cell(shelf_location)
        if cell.shelf_id is None:
            raise ValueError(
                f"Cannot place product {product_id} at {shelf_location}: no shelf exists at this location."
            )
        if cell.product_id is not None:
            raise ValueError(
                f"Shelf at {shelf_location} already holds product {cell.product_id}."
            )
        if not self.is_accessible(shelf_location):
            raise ValueError(
                f"Cannot place product {product_id} at {shelf_location}: location is inaccessible."
            )

        product = Product(
            product_id=product_id,
            shelf_location=shelf_location,
            collected=collected,
            delivered=delivered,
            assigned_task_id=assigned_task_id,
        )
        self.products[product_id] = product

        if not collected:
            self._set_cell(
                shelf_location,
                CellType.PRODUCT,
                shelf_id=cell.shelf_id,
                product_id=product_id,
            )
        return product

    def collect_product(self, product_id: str) -> Product:
        """Mark a product as collected and revert its cell back to SHELF."""
        if product_id not in self.products:
            raise ValueError(f"Unknown product_id: {product_id}")
        product = self.products[product_id]
        if product.collected:
            raise ValueError(f"Product {product_id} has already been collected.")
        product.collected = True
        cell = self.get_cell(product.shelf_location)
        self._set_cell(
            product.shelf_location,
            CellType.SHELF,
            shelf_id=cell.shelf_id,
            product_id=None,
        )
        return product

    def deliver_product(self, product_id: str) -> Product:
        """Mark a collected product as delivered to a packing station."""
        if product_id not in self.products:
            raise ValueError(f"Unknown product_id: {product_id}")
        product = self.products[product_id]
        if not product.collected:
            raise ValueError(f"Product {product_id} cannot be delivered before collection.")
        if product.delivered:
            raise ValueError(f"Product {product_id} has already been delivered.")
        product.delivered = True
        return product

    def is_obstacle(self, pos: Position) -> bool:
        """Return True if `pos` contains a shelf, product, or obstacle."""
        if not self.is_within_bounds(pos):
            return False
        cell = CellType(self.grid[pos[0], pos[1]])
        return cell in (CellType.SHELF, CellType.PRODUCT, CellType.OBSTACLE)

    def is_walkable(self, pos: Position, allow_goal: Position | None = None) -> bool:
        """Return True if a robot can traverse the cell at `pos`.

        Shelves, products, and obstacles are non-walkable unless `pos` matches `allow_goal`
        (for example, when approaching a shelf or packing station).
        """
        row, col = pos
        if not (0 <= row < self.height and 0 <= col < self.width):
            return False
        if allow_goal is not None and pos == allow_goal:
            return True
        ct = self.cells[row][col].cell_type
        return ct == CellType.EMPTY or ct == CellType.PACKING_STATION or ct == CellType.PATH

    def get_neighbors(self, pos: Position, allow_goal: Position | None = None) -> list[Position]:
        """Return valid 4-directional (N, S, W, E) walkable neighbor coordinates."""
        row, col = pos
        height = self.height
        width = self.width
        cells = self.cells
        result: list[Position] = []
        for nr, nc in ((row - 1, col), (row + 1, col), (row, col - 1), (row, col + 1)):
            if 0 <= nr < height and 0 <= nc < width:
                if allow_goal is not None and nr == allow_goal[0] and nc == allow_goal[1]:
                    result.append((nr, nc))
                else:
                    ct = cells[nr][nc].cell_type
                    if ct == CellType.EMPTY or ct == CellType.PACKING_STATION or ct == CellType.PATH:
                        result.append((nr, nc))
        return result

    def is_accessible(self, pos: Position, from_pos: Position | None = None) -> bool:
        """Return True if `pos` is reachable over walkable cells."""
        if not self.is_within_bounds(pos):
            return False

        starts: list[Position]
        if from_pos is not None:
            if not self.is_within_bounds(from_pos):
                return False
            starts = [from_pos]
        elif self.packing_stations:
            starts = [s.position for s in self.packing_stations.values()]
        else:
            return len(self.get_neighbors(pos)) > 0

        for start in starts:
            if start == pos:
                return True
            visited: set[Position] = {start}
            queue: deque[Position] = deque([start])
            while queue:
                current = queue.popleft()
                for neighbor in self.get_neighbors(current, allow_goal=pos):
                    if neighbor == pos:
                        return True
                    if neighbor not in visited:
                        visited.add(neighbor)
                        queue.append(neighbor)
        return False

    def get_walkable_spawn_positions(self) -> list[Position]:
        """Return all empty floor coordinates suitable for spawning robots."""
        rows, cols = np.where(self.grid == CellType.EMPTY)
        return [(int(r), int(c)) for r, c in zip(rows, cols)]

    def reset(self, keep_layout: bool = False) -> None:
        """Reset the warehouse either completely or preserving shelves and stations."""
        if not keep_layout:
            self._init_cells()
            self.shelves.clear()
            self.products.clear()
            self.packing_stations.clear()
            self.obstacles.clear()
            return

        for product in self.products.values():
            product.collected = False
            product.delivered = False
            product.assigned_task_id = None
            cell = self.get_cell(product.shelf_location)
            self._set_cell(
                product.shelf_location,
                CellType.PRODUCT,
                shelf_id=cell.shelf_id,
                product_id=product.product_id,
            )
