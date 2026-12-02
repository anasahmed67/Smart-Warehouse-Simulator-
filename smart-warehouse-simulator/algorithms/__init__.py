"""Pluggable pathfinding, task assignment, and collision avoidance algorithms."""

from algorithms.astar import AStarPathfinder, Pathfinder, PathfindingResult
from algorithms.bfs import BFSPathfinder
from algorithms.collision_avoidance import (
    BaseCollisionAvoidance,
    CentralizedMovementCoordinator,
    DeadlockEvent,
    PriorityCollisionAvoidance,
)
from algorithms.task_assignment import (
    BaseTaskAssigner,
    FirstAvailableTaskAssigner,
    NearestTaskAssigner,
)

__all__ = [
    "AStarPathfinder",
    "BFSPathfinder",
    "BaseCollisionAvoidance",
    "BaseTaskAssigner",
    "CentralizedMovementCoordinator",
    "DeadlockEvent",
    "FirstAvailableTaskAssigner",
    "NearestTaskAssigner",
    "Pathfinder",
    "PathfindingComparison",
    "PathfindingResult",
    "PriorityCollisionAvoidance",
    "compare_pathfinding",
]


def __getattr__(name: str) -> object:
    """Lazily resolve analytics comparison helpers to avoid circular imports."""
    if name in ("PathfindingComparison", "compare_pathfinding"):
        from analytics import comparison

        return getattr(comparison, name)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
