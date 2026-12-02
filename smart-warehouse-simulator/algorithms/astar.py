"""A* pathfinding algorithm for 2D warehouse grids."""

from __future__ import annotations

import heapq
import time
from dataclasses import dataclass
from typing import Protocol

from simulation.warehouse import Position, Warehouse


@dataclass(frozen=True)
class PathfindingResult:
    """Structured result returned by pathfinding algorithms with performance metrics."""

    algorithm: str
    path: list[Position]
    nodes_explored: int
    execution_time: float

    @property
    def path_found(self) -> bool:
        """Return True if a valid non-empty path was found."""
        return len(self.path) > 0

    @property
    def path_length(self) -> int:
        """Return the number of movement steps in the path."""
        return max(0, len(self.path) - 1)


class Pathfinder(Protocol):
    """Protocol for pluggable 2D grid pathfinding algorithms."""

    def find_path(
        self,
        warehouse: Warehouse,
        start: Position,
        goal: Position,
    ) -> list[Position]:
        """Return a path from `start` to `goal` as an ordered list of positions."""
        ...


class AStarPathfinder:
    """A* shortest-path search using Manhattan distance heuristic."""

    def __init__(self) -> None:
        self.last_nodes_explored: int = 0
        self.last_execution_time: float = 0.0
        self.last_result: PathfindingResult | None = None

    @staticmethod
    def heuristic(a: Position, b: Position) -> int:
        """Compute Manhattan distance between two grid coordinates."""
        return abs(a[0] - b[0]) + abs(a[1] - b[1])

    def find_path(
        self,
        warehouse: Warehouse,
        start: Position,
        goal: Position,
        blocked_cells: set[Position] | None = None,
    ) -> list[Position]:
        """Find an optimal path from `start` to `goal` on the warehouse grid.

        Returns an empty list if no valid path exists.
        """
        return self.find_path_with_metrics(
            warehouse, start, goal, blocked_cells=blocked_cells
        ).path

    def find_path_with_metrics(
        self,
        warehouse: Warehouse,
        start: Position,
        goal: Position,
        blocked_cells: set[Position] | None = None,
    ) -> PathfindingResult:
        """Find an optimal path and return a `PathfindingResult` with metrics."""
        if not warehouse.is_within_bounds(start) or not warehouse.is_within_bounds(goal):
            raise ValueError(f"Start {start} or goal {goal} is out of warehouse bounds.")

        t0 = time.perf_counter()

        if start == goal:
            result = PathfindingResult(
                algorithm="A*",
                path=[start],
                nodes_explored=1,
                execution_time=time.perf_counter() - t0,
            )
            self._record_result(result)
            return result

        open_heap: list[tuple[int, int, Position]] = [(self.heuristic(start, goal), 0, start)]
        came_from: dict[Position, Position] = {}
        g_score: dict[Position, int] = {start: 0}
        closed: set[Position] = set()
        tie_breaker = 0
        nodes_explored = 0

        while open_heap:
            _, _, current = heapq.heappop(open_heap)
            if current in closed:
                continue
            closed.add(current)
            nodes_explored += 1

            if current == goal:
                path = self._reconstruct_path(came_from, current)
                result = PathfindingResult(
                    algorithm="A*",
                    path=path,
                    nodes_explored=nodes_explored,
                    execution_time=time.perf_counter() - t0,
                )
                self._record_result(result)
                return result

            for neighbor in warehouse.get_neighbors(current, allow_goal=goal):
                if neighbor in closed:
                    continue
                if blocked_cells and neighbor != goal and neighbor in blocked_cells:
                    continue
                tentative_g = g_score[current] + 1
                if neighbor not in g_score or tentative_g < g_score[neighbor]:
                    came_from[neighbor] = current
                    g_score[neighbor] = tentative_g
                    tie_breaker += 1
                    f_score = tentative_g + self.heuristic(neighbor, goal)
                    heapq.heappush(open_heap, (f_score, tie_breaker, neighbor))

        result = PathfindingResult(
            algorithm="A*",
            path=[],
            nodes_explored=nodes_explored,
            execution_time=time.perf_counter() - t0,
        )
        self._record_result(result)
        return result

    def _record_result(self, result: PathfindingResult) -> None:
        """Store metrics from the most recent search."""
        self.last_nodes_explored = result.nodes_explored
        self.last_execution_time = result.execution_time
        self.last_result = result

    @staticmethod
    def _reconstruct_path(
        came_from: dict[Position, Position],
        current: Position,
    ) -> list[Position]:
        """Reconstruct path from start to goal using parent pointers."""
        path = [current]
        while current in came_from:
            current = came_from[current]
            path.append(current)
        path.reverse()
        return path
