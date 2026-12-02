"""Breadth-First Search (BFS) pathfinding algorithm for 2D warehouse grids."""

from __future__ import annotations

import time
from collections import deque

from algorithms.astar import PathfindingResult
from simulation.warehouse import Position, Warehouse


class BFSPathfinder:
    """Unweighted shortest-path search using Breadth-First Search."""

    def __init__(self) -> None:
        self.last_nodes_explored: int = 0
        self.last_execution_time: float = 0.0
        self.last_result: PathfindingResult | None = None

    def find_path(
        self,
        warehouse: Warehouse,
        start: Position,
        goal: Position,
        blocked_cells: set[Position] | None = None,
    ) -> list[Position]:
        """Find a shortest path from `start` to `goal` on the warehouse grid.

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
        """Find a shortest path and return a `PathfindingResult` with metrics."""
        if not warehouse.is_within_bounds(start) or not warehouse.is_within_bounds(goal):
            raise ValueError(f"Start {start} or goal {goal} is out of warehouse bounds.")

        t0 = time.perf_counter()

        if start == goal:
            result = PathfindingResult(
                algorithm="BFS",
                path=[start],
                nodes_explored=1,
                execution_time=time.perf_counter() - t0,
            )
            self._record_result(result)
            return result

        queue: deque[Position] = deque([start])
        came_from: dict[Position, Position] = {}
        visited: set[Position] = {start}
        nodes_explored = 0

        while queue:
            current = queue.popleft()
            nodes_explored += 1

            if current == goal:
                path = self._reconstruct_path(came_from, current)
                result = PathfindingResult(
                    algorithm="BFS",
                    path=path,
                    nodes_explored=nodes_explored,
                    execution_time=time.perf_counter() - t0,
                )
                self._record_result(result)
                return result

            for neighbor in warehouse.get_neighbors(current, allow_goal=goal):
                if blocked_cells and neighbor != goal and neighbor in blocked_cells:
                    continue
                if neighbor not in visited:
                    visited.add(neighbor)
                    came_from[neighbor] = current
                    queue.append(neighbor)

        result = PathfindingResult(
            algorithm="BFS",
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
