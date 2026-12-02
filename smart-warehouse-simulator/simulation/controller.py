"""Fleet controller coordinating task assignment, pathfinding, and collision avoidance."""

from __future__ import annotations

from algorithms.collision_avoidance import BaseCollisionAvoidance, DeadlockEvent
from algorithms.task_assignment import BaseTaskAssigner
from simulation.robot import Robot, RobotStatus
from simulation.task import Task, TaskStatus
from simulation.warehouse import CellType, Position, Warehouse


class FleetController:
    """Coordinates robot-to-task dispatch, route planning, and safe movement per tick."""

    def __init__(
        self,
        warehouse: Warehouse,
        pathfinder: object,
        task_assigner: BaseTaskAssigner,
        collision_avoidance: BaseCollisionAvoidance,
        deadlock_wait_threshold: int = 3,
    ) -> None:
        self.warehouse = warehouse
        self.pathfinder = pathfinder
        self.task_assigner = task_assigner
        self.collision_avoidance = collision_avoidance
        self.deadlock_wait_threshold = max(1, deadlock_wait_threshold)
        self.deadlock_events: list[DeadlockEvent] = []
        self.deadlock_recoveries: int = 0
        self.planned_path_lengths: list[int] = []

    def step(
        self,
        current_step: int,
        robots: list[Robot],
        tasks: dict[str, Task],
    ) -> int:
        """Execute one coordination tick across the fleet.

        Returns the number of collision/yield events resolved during the tick.
        """
        self._assign_pending_tasks(current_step, robots, tasks)
        proposed_moves = self._propose_moves(robots)
        approved_moves, conflicts = self.collision_avoidance.resolve(robots, proposed_moves)
        self._apply_moves(current_step, robots, tasks, approved_moves)
        self._handle_deadlocks(current_step, robots)
        return conflicts

    def _assign_pending_tasks(
        self,
        current_step: int,
        robots: list[Robot],
        tasks: dict[str, Task],
    ) -> None:
        """Match idle robots with pending tasks using the configured assigner."""
        available_robots = [r for r in robots if r.is_available]
        pending_tasks = [t for t in tasks.values() if t.status == TaskStatus.PENDING]
        if not available_robots or not pending_tasks:
            return

        assignments = self.task_assigner.assign(available_robots, pending_tasks)
        for robot, task in assignments:
            path = self.pathfinder.find_path(  # type: ignore[attr-defined]
                self.warehouse, robot.position, task.pickup_pos
            )
            if not path:
                task.mark_failed(current_step, reason="No valid path to product.")
                continue

            task.assign(robot.robot_id, current_step)
            robot.assign_destination(
                task.pickup_pos,
                task_id=task.task_id,
                status=RobotStatus.MOVING_TO_PRODUCT,
            )
            robot.set_path(path)
            self.planned_path_lengths.append(max(0, len(path) - 1))

    def _propose_moves(self, robots: list[Robot]) -> dict[str, Position]:
        """Collect each robot's desired next grid cell for this tick."""
        occupied = {r.position for r in robots}
        proposals: dict[str, Position] = {}
        for robot in robots:
            if robot.status in (
                RobotStatus.MOVING_TO_PRODUCT,
                RobotStatus.MOVING_TO_PACKING,
                RobotStatus.WAITING,
            ):
                next_pos = robot.peek_next_position()
                proposals[robot.robot_id] = next_pos if next_pos is not None else robot.position
            elif (
                robot.is_available
                and self.warehouse.get_cell(robot.position).cell_type == CellType.PACKING_STATION
            ):
                # Vacate packing stations when idle so incoming delivery robots are not blocked.
                free_neighbors = [
                    n
                    for n in self.warehouse.get_neighbors(robot.position)
                    if n not in occupied
                    and self.warehouse.get_cell(n).cell_type != CellType.PACKING_STATION
                ]
                proposals[robot.robot_id] = free_neighbors[0] if free_neighbors else robot.position
            else:
                proposals[robot.robot_id] = robot.position
        return proposals

    def _apply_moves(
        self,
        current_step: int,
        robots: list[Robot],
        tasks: dict[str, Task],
        approved_moves: dict[str, Position],
    ) -> None:
        """Advance approved robots, handle waits, and process collection/delivery."""
        for robot in robots:
            if robot.is_available:
                target_pos = approved_moves.get(robot.robot_id, robot.position)
                if target_pos != robot.position:
                    robot.update_position(target_pos, warehouse=self.warehouse)
                    robot.status = RobotStatus.IDLE
                    robot.total_active_time += 1
                    robot.ticks_elapsed += 1
                else:
                    robot.record_idle()
                continue

            if robot.status == RobotStatus.COLLECTING:
                self._process_collection(current_step, robot, tasks)
                continue

            if robot.status == RobotStatus.DELIVERING:
                self._process_delivery(current_step, robot, tasks)
                continue

            target_pos = approved_moves.get(robot.robot_id, robot.position)
            if robot.position != robot.destination:
                if target_pos != robot.position and robot.peek_next_position() == target_pos:
                    robot.step_along_path()
                else:
                    robot.record_wait()
            elif robot.status == RobotStatus.WAITING and robot.resume_status is not None:
                robot.status = robot.resume_status
                robot.resume_status = None
                robot.consecutive_waits = 0

            if robot.current_task_id is None:
                continue

            task = tasks[robot.current_task_id]
            if robot.status == RobotStatus.MOVING_TO_PRODUCT and robot.position == task.pickup_pos:
                self._process_collection(current_step, robot, tasks)
            elif (
                robot.status == RobotStatus.MOVING_TO_PACKING
                and robot.position == task.dropoff_pos
            ):
                self._process_delivery(current_step, robot, tasks)

    def _process_collection(
        self,
        current_step: int,
        robot: Robot,
        tasks: dict[str, Task],
    ) -> None:
        """Advance product collection and plan delivery route once collected."""
        if robot.current_task_id is None:
            return
        task = tasks[robot.current_task_id]
        if not robot.collect_product(warehouse=self.warehouse, product_id=task.product_id):
            return

        task.mark_picked_up(current_step)
        dropoff_path = self.pathfinder.find_path(  # type: ignore[attr-defined]
            self.warehouse, robot.position, task.dropoff_pos
        )
        if not dropoff_path:
            task.mark_failed(current_step, reason="No valid path to packing station.")
            robot.current_task_id = None
            robot.destination = None
            robot.path.clear()
            robot.status = RobotStatus.IDLE
            return

        robot.assign_destination(task.dropoff_pos, status=RobotStatus.MOVING_TO_PACKING)
        robot.set_path(dropoff_path)
        self.planned_path_lengths.append(max(0, len(dropoff_path) - 1))

    def _process_delivery(
        self,
        current_step: int,
        robot: Robot,
        tasks: dict[str, Task],
    ) -> None:
        """Advance product delivery and mark task/product completed when finished."""
        if robot.current_task_id is None:
            return
        task = tasks[robot.current_task_id]
        if not robot.deliver_product():
            return

        task.mark_completed(current_step)
        if task.product_id is not None and task.product_id in self.warehouse.products:
            self.warehouse.deliver_product(task.product_id)

    def _find_path_avoiding(
        self,
        start: Position,
        goal: Position,
        blocked_cells: set[Position],
    ) -> list[Position]:
        """Request a path avoiding `blocked_cells`, with fallback for custom pathfinders."""
        try:
            return self.pathfinder.find_path(  # type: ignore[attr-defined]
                self.warehouse,
                start,
                goal,
                blocked_cells=blocked_cells,
            )
        except TypeError:
            return self.pathfinder.find_path(  # type: ignore[attr-defined]
                self.warehouse,
                start,
                goal,
            )

    def _handle_deadlocks(self, current_step: int, robots: list[Robot]) -> None:
        """Detect repeatedly blocked robots and attempt route recalculation or yield recovery."""
        occupied = {r.position for r in robots}
        by_position = {r.position: r for r in robots}

        for robot in robots:
            if robot.consecutive_waits < self.deadlock_wait_threshold or robot.destination is None:
                continue

            other_positions = occupied - {robot.position}
            current_next = robot.peek_next_position()
            new_path = self._find_path_avoiding(robot.position, robot.destination, other_positions)
            if new_path and len(new_path) > 1 and new_path[1] != current_next:
                robot.set_path(new_path)
                self.deadlock_events.append(
                    DeadlockEvent(
                        step=current_step,
                        robot_id=robot.robot_id,
                        position=robot.position,
                        wait_ticks=robot.consecutive_waits,
                        action="replan_route",
                        new_path_found=True,
                    )
                )
                robot.consecutive_waits = 0
                self.deadlock_recoveries += 1
                break

            # If an idle robot is directly blocking the next step, sidestep the idle robot.
            next_cell = robot.peek_next_position()
            blocker = by_position.get(next_cell) if next_cell is not None else None
            if blocker is not None and blocker.is_available:
                free_neighbors = [
                    n for n in self.warehouse.get_neighbors(blocker.position) if n not in occupied
                ]
                non_station = [
                    n
                    for n in free_neighbors
                    if self.warehouse.get_cell(n).cell_type != CellType.PACKING_STATION
                ]
                chosen_neighbors = non_station or free_neighbors
                if chosen_neighbors:
                    occupied.remove(blocker.position)
                    del by_position[blocker.position]
                    blocker.position = chosen_neighbors[0]
                    blocker.distance_travelled += 1
                    occupied.add(blocker.position)
                    by_position[blocker.position] = blocker
                    self.deadlock_events.append(
                        DeadlockEvent(
                            step=current_step,
                            robot_id=robot.robot_id,
                            position=robot.position,
                            wait_ticks=robot.consecutive_waits,
                            action="sidestep_idle_robot",
                            new_path_found=False,
                        )
                    )
                    robot.consecutive_waits = 0
                    self.deadlock_recoveries += 1
                    continue
                # If blocker is boxed in by another idle robot, nudge that idle neighbor first.
                unblocked = False
                for adj in self.warehouse.get_neighbors(blocker.position):
                    adj_robot = by_position.get(adj)
                    if adj_robot is not None and adj_robot.is_available:
                        adj_free = [
                            n for n in self.warehouse.get_neighbors(adj_robot.position) if n not in occupied
                        ]
                        if adj_free:
                            occupied.remove(adj_robot.position)
                            del by_position[adj_robot.position]
                            adj_robot.position = adj_free[0]
                            adj_robot.distance_travelled += 1
                            occupied.add(adj_robot.position)
                            by_position[adj_robot.position] = adj_robot
                            self.deadlock_events.append(
                                DeadlockEvent(
                                    step=current_step,
                                    robot_id=robot.robot_id,
                                    position=robot.position,
                                    wait_ticks=robot.consecutive_waits,
                                    action="sidestep_idle_robot",
                                    new_path_found=False,
                                )
                            )
                            robot.consecutive_waits = 0
                            self.deadlock_recoveries += 1
                            unblocked = True
                            break
                if unblocked:
                    continue

            # Otherwise sidestep this robot to a free adjacent cell and replan if possible.
            free_yield = [
                n
                for n in self.warehouse.get_neighbors(robot.position)
                if n not in occupied and n != next_cell
            ]
            if free_yield:
                occupied.remove(robot.position)
                del by_position[robot.position]
                robot.position = free_yield[0]
                robot.distance_travelled += 1
                occupied.add(robot.position)
                by_position[robot.position] = robot
                replanned = self._find_path_avoiding(
                    robot.position, robot.destination, occupied - {robot.position}
                )
                if not replanned:
                    replanned = self.pathfinder.find_path(  # type: ignore[attr-defined]
                        self.warehouse, robot.position, robot.destination
                    )
                if replanned:
                    robot.set_path(replanned)
                else:
                    robot.path.clear()
                self.deadlock_events.append(
                    DeadlockEvent(
                        step=current_step,
                        robot_id=robot.robot_id,
                        position=robot.position,
                        wait_ticks=robot.consecutive_waits,
                        action="sidestep_yield",
                        new_path_found=bool(replanned),
                    )
                )
                robot.consecutive_waits = 0
                self.deadlock_recoveries += 1
                break

            self.deadlock_events.append(
                DeadlockEvent(
                    step=current_step,
                    robot_id=robot.robot_id,
                    position=robot.position,
                    wait_ticks=robot.consecutive_waits,
                    action="wait_and_retry",
                    new_path_found=False,
                )
            )
            robot.consecutive_waits = 0
