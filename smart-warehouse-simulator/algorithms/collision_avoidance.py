"""Multi-robot collision avoidance strategies and centralized movement coordination."""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass

from simulation.robot import Robot, RobotStatus
from simulation.warehouse import Position


@dataclass(frozen=True)
class DeadlockEvent:
    """Record of a detected deadlock/blocking event and its recovery action."""

    step: int
    robot_id: str
    position: Position
    wait_ticks: int
    action: str
    new_path_found: bool


class BaseCollisionAvoidance(ABC):
    """Abstract base class for resolving multi-robot movement conflicts."""

    @abstractmethod
    def resolve(
        self,
        robots: list[Robot],
        proposed_moves: dict[str, Position],
    ) -> tuple[dict[str, Position], int]:
        """Resolve vertex and swap conflicts among proposed robot moves.

        Returns `(approved_moves, conflict_count)`.
        """


class PriorityCollisionAvoidance(BaseCollisionAvoidance):
    """Centralized movement coordinator with fair priority-based conflict resolution.

    Before each simulation tick, collects every robot's intended next position and
    resolves:
    - Stationary occupation conflicts (cannot move into a cell occupied by a staying robot)
    - Vertex conflicts (multiple robots requesting the same cell)
    - Head-on swap conflicts (two robots attempting to swap cells in one tick)

    Priority order:
    1. Robots that have been waiting longer (`consecutive_waits`, then `wait_steps`)
    2. Robots carrying a product to the packing station
    3. Deterministic tie-breaker by `robot_id`
    """

    @staticmethod
    def _priority_key(robot: Robot) -> tuple[int, int, int, str]:
        is_carrying = (
            0
            if (
                robot.status == RobotStatus.CARRYING_TO_DROPOFF
                or robot.resume_status == RobotStatus.CARRYING_TO_DROPOFF
            )
            else 1
        )
        return (-robot.consecutive_waits, is_carrying, -robot.wait_steps, robot.robot_id)

    def resolve(
        self,
        robots: list[Robot],
        proposed_moves: dict[str, Position],
    ) -> tuple[dict[str, Position], int]:
        """Approve conflict-free moves and hold blocked robots at their current cells."""
        if not robots:
            return {}, 0

        ordered = sorted(robots, key=self._priority_key)
        priority_rank = {r.robot_id: idx for idx, r in enumerate(ordered)}
        current_positions = {r.robot_id: r.position for r in robots}
        desired_positions = {
            r.robot_id: proposed_moves.get(r.robot_id, r.position) for r in robots
        }
        approved = dict(desired_positions)

        # Iteratively hold conflicting movers until no vertex or swap conflicts remain.
        while True:
            changed = False

            # 1. Cannot move into a cell occupied by a robot that is staying in place.
            staying_cells = {
                current_positions[rid]: rid
                for rid, pos in approved.items()
                if pos == current_positions[rid]
            }
            for robot in ordered:
                rid = robot.robot_id
                if approved[rid] != current_positions[rid] and approved[rid] in staying_cells:
                    approved[rid] = current_positions[rid]
                    changed = True
            if changed:
                continue

            # 2. Vertex conflicts: multiple moving robots targeting the same cell.
            cell_claimants: dict[Position, list[str]] = {}
            for robot in ordered:
                rid = robot.robot_id
                cell_claimants.setdefault(approved[rid], []).append(rid)

            for cell, claimants in cell_claimants.items():
                if len(claimants) > 1:
                    # Ordered list already puts highest-priority robot first.
                    for loser_id in claimants[1:]:
                        if approved[loser_id] != current_positions[loser_id]:
                            approved[loser_id] = current_positions[loser_id]
                            changed = True
            if changed:
                continue

            # 3. Head-on swap conflicts: A->B and B->A in the same tick.
            for i, robot_a in enumerate(ordered):
                id_a = robot_a.robot_id
                pos_a = current_positions[id_a]
                next_a = approved[id_a]
                if next_a == pos_a:
                    continue
                for robot_b in ordered[i + 1 :]:
                    id_b = robot_b.robot_id
                    pos_b = current_positions[id_b]
                    next_b = approved[id_b]
                    if next_a == pos_b and next_b == pos_a:
                        # Hold the lower-priority robot (robot_b, higher rank index).
                        if priority_rank[id_a] < priority_rank[id_b]:
                            approved[id_b] = pos_b
                        else:
                            approved[id_a] = pos_a
                        changed = True
                        break
                if changed:
                    break

            if not changed:
                break

        conflicts = sum(
            1
            for r in robots
            if desired_positions[r.robot_id] != current_positions[r.robot_id]
            and approved[r.robot_id] == current_positions[r.robot_id]
        )
        return approved, conflicts


CentralizedMovementCoordinator = PriorityCollisionAvoidance
