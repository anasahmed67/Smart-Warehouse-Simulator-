"""Task-to-robot assignment strategies."""

from __future__ import annotations

from abc import ABC, abstractmethod

from simulation.robot import Robot
from simulation.task import Task


class BaseTaskAssigner(ABC):
    """Abstract base class for robot task assignment policies."""

    @abstractmethod
    def assign(
        self,
        available_robots: list[Robot],
        pending_tasks: list[Task],
    ) -> list[tuple[Robot, Task]]:
        """Return a list of (robot, task) assignments for the current tick."""


class FirstAvailableTaskAssigner(BaseTaskAssigner):
    """Assigns pending tasks in order to the first available robots."""

    def assign(
        self,
        available_robots: list[Robot],
        pending_tasks: list[Task],
    ) -> list[tuple[Robot, Task]]:
        """Pair each pending task with the next available robot in order."""
        return list(zip(available_robots, pending_tasks))


class NearestTaskAssigner(BaseTaskAssigner):
    """Assigns each pending task to the closest available robot by Manhattan distance."""

    def assign(
        self,
        available_robots: list[Robot],
        pending_tasks: list[Task],
    ) -> list[tuple[Robot, Task]]:
        """Greedily pair pending tasks with nearest available robots."""
        assignments: list[tuple[Robot, Task]] = []
        remaining_robots = list(available_robots)

        for task in pending_tasks:
            if not remaining_robots:
                break
            nearest = min(
                remaining_robots,
                key=lambda r: (
                    abs(r.position[0] - task.pickup_pos[0])
                    + abs(r.position[1] - task.pickup_pos[1]),
                    r.robot_id,
                ),
            )
            assignments.append((nearest, task))
            remaining_robots.remove(nearest)

        return assignments
