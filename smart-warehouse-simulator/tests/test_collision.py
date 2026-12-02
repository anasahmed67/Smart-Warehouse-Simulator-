"""Unit tests for multi-robot collision avoidance."""

from algorithms.collision_avoidance import PriorityCollisionAvoidance
from simulation.robot import Robot, RobotStatus


def test_vertex_collision_holds_lower_priority_robot() -> None:
    r1 = Robot(robot_id="R-1", position=(0, 0), status=RobotStatus.CARRYING_TO_DROPOFF)
    r2 = Robot(robot_id="R-2", position=(0, 2), status=RobotStatus.MOVING_TO_PICKUP)

    resolver = PriorityCollisionAvoidance()
    approved, conflicts = resolver.resolve(
        [r1, r2],
        {"R-1": (0, 1), "R-2": (0, 1)},
    )

    assert approved["R-1"] == (0, 1)
    assert approved["R-2"] == (0, 2)
    assert conflicts == 1


def test_swap_collision_is_prevented() -> None:
    r1 = Robot(robot_id="R-1", position=(0, 0), status=RobotStatus.MOVING_TO_PICKUP)
    r2 = Robot(robot_id="R-2", position=(0, 1), status=RobotStatus.MOVING_TO_PICKUP)

    resolver = PriorityCollisionAvoidance()
    approved, conflicts = resolver.resolve(
        [r1, r2],
        {"R-1": (0, 1), "R-2": (0, 0)},
    )

    assert len(set(approved.values())) == 2
    assert not (approved["R-1"] == (0, 1) and approved["R-2"] == (0, 0))
    assert conflicts >= 1


def test_stationary_robot_cannot_be_overlapped_by_higher_priority_mover() -> None:
    r1 = Robot(robot_id="R-1", position=(0, 0), status=RobotStatus.CARRYING_TO_DROPOFF)
    r2 = Robot(robot_id="R-2", position=(0, 1), status=RobotStatus.IDLE)

    resolver = PriorityCollisionAvoidance()
    approved, conflicts = resolver.resolve(
        [r1, r2],
        {"R-1": (0, 1), "R-2": (0, 1)},
    )

    assert approved["R-1"] == (0, 0)
    assert approved["R-2"] == (0, 1)
    assert len(set(approved.values())) == 2
    assert conflicts == 1


def test_chain_conflict_with_stationary_end_holds_all_blocked_robots() -> None:
    r1 = Robot(robot_id="R-1", position=(0, 0), status=RobotStatus.MOVING_TO_PICKUP)
    r2 = Robot(robot_id="R-2", position=(0, 1), status=RobotStatus.MOVING_TO_PICKUP)
    r3 = Robot(robot_id="R-3", position=(0, 2), status=RobotStatus.IDLE)

    resolver = PriorityCollisionAvoidance()
    approved, conflicts = resolver.resolve(
        [r1, r2, r3],
        {"R-1": (0, 1), "R-2": (0, 2), "R-3": (0, 2)},
    )

    assert approved == {"R-1": (0, 0), "R-2": (0, 1), "R-3": (0, 2)}
    assert len(set(approved.values())) == 3
    assert conflicts == 2


def test_waiting_robot_receives_higher_priority_fairness() -> None:
    r1 = Robot(
        robot_id="R-1",
        position=(0, 0),
        status=RobotStatus.CARRYING_TO_DROPOFF,
        consecutive_waits=0,
    )
    r2 = Robot(
        robot_id="R-2",
        position=(0, 2),
        status=RobotStatus.MOVING_TO_PICKUP,
        consecutive_waits=2,
    )

    resolver = PriorityCollisionAvoidance()
    approved, conflicts = resolver.resolve(
        [r1, r2],
        {"R-1": (0, 1), "R-2": (0, 1)},
    )

    assert approved["R-2"] == (0, 1)
    assert approved["R-1"] == (0, 0)
    assert conflicts == 1
