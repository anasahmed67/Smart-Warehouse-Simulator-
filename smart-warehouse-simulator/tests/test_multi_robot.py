"""Comprehensive tests for multi-robot simulation, coordination, deadlock recovery, and assignment."""

from __future__ import annotations

from pathlib import Path

from algorithms.astar import AStarPathfinder
from algorithms.collision_avoidance import PriorityCollisionAvoidance
from algorithms.task_assignment import FirstAvailableTaskAssigner, NearestTaskAssigner
from simulation.controller import FleetController
from simulation.engine import SimulationConfig, SimulationEngine
from simulation.robot import Robot, RobotStatus
from simulation.task import Task, TaskStatus
from simulation.warehouse import PackingStation, Shelf, Warehouse
from visualization.warehouse_view import WarehouseRenderer


def _assert_no_collisions(engine: SimulationEngine) -> None:
    """Verify no two robots ever occupied the same cell on any recorded tick."""
    for snap in engine.history:
        positions = list(snap.robot_positions.values())
        assert len(positions) == len(set(positions)), (
            f"Collision detected at step {snap.step}: {snap.robot_positions}"
        )


def test_two_robots_operating_simultaneously_without_collisions() -> None:
    config_path = Path(__file__).resolve().parent.parent / "data" / "warehouse_config.json"
    warehouse = Warehouse.from_json(config_path)
    for idx, shelf in enumerate(list(warehouse.shelves.values())[:6], start=1):
        warehouse.place_product(f"P-{idx}", shelf.position)
    controller = FleetController(
        warehouse=warehouse,
        pathfinder=AStarPathfinder(),
        task_assigner=NearestTaskAssigner(),
        collision_avoidance=PriorityCollisionAvoidance(),
    )
    engine = SimulationEngine(
        warehouse=warehouse,
        controller=controller,
        config=SimulationConfig(
            num_robots=2,
            max_steps=120,
            task_arrival_rate=0.6,
            random_seed=42,
            auto_generate_tasks=True,
        ),
    )
    engine.initialize_fleet()
    engine.run(steps=120)

    assert len(engine.robots) == 2
    assert len({r.robot_id for r in engine.robots}) == 2
    _assert_no_collisions(engine)
    stats = engine.get_statistics()
    assert stats["completed_tasks"] >= 2
    assert all(r.distance_travelled > 0 for r in engine.robots)


def test_five_robots_operating_simultaneously_without_collisions() -> None:
    config_path = Path(__file__).resolve().parent.parent / "data" / "warehouse_config.json"
    warehouse = Warehouse.from_json(config_path)
    for idx, shelf in enumerate(list(warehouse.shelves.values())[:12], start=1):
        warehouse.place_product(f"P-{idx}", shelf.position)
    controller = FleetController(
        warehouse=warehouse,
        pathfinder=AStarPathfinder(),
        task_assigner=NearestTaskAssigner(),
        collision_avoidance=PriorityCollisionAvoidance(),
    )
    engine = SimulationEngine(
        warehouse=warehouse,
        controller=controller,
        config=SimulationConfig(
            num_robots=5,
            max_steps=150,
            task_arrival_rate=0.8,
            random_seed=7,
            auto_generate_tasks=True,
        ),
    )
    engine.initialize_fleet()
    engine.run(steps=150)

    assert len(engine.robots) == 5
    assert len({r.robot_id for r in engine.robots}) == 5
    _assert_no_collisions(engine)
    stats = engine.get_statistics()
    assert stats["completed_tasks"] >= 5


def test_multiple_robots_requesting_same_cell_in_engine() -> None:
    warehouse = Warehouse(
        width=5,
        height=5,
        shelves=[Shelf(shelf_id="S-1", position=(4, 2))],
        packing_stations=[PackingStation(station_id="PS-1", position=(4, 4))],
    )
    controller = FleetController(
        warehouse=warehouse,
        pathfinder=AStarPathfinder(),
        task_assigner=FirstAvailableTaskAssigner(),
        collision_avoidance=PriorityCollisionAvoidance(),
    )
    engine = SimulationEngine(
        warehouse=warehouse,
        controller=controller,
        config=SimulationConfig(num_robots=3, max_steps=10, auto_generate_tasks=False),
    )
    # Place 3 robots around (1, 2) and send all of them toward (1, 2)
    r1 = Robot(robot_id="R-1", position=(0, 2))
    r2 = Robot(robot_id="R-2", position=(1, 1))
    r3 = Robot(robot_id="R-3", position=(1, 3))
    for r in (r1, r2, r3):
        r.assign_destination((1, 2), task_id=f"T-{r.robot_id}", status=RobotStatus.MOVING_TO_PRODUCT)
        r.set_path([(1, 2)])
        engine.tasks[f"T-{r.robot_id}"] = Task(
            task_id=f"T-{r.robot_id}", pickup_pos=(1, 2), dropoff_pos=(4, 4)
        )
    engine.robots = [r1, r2, r3]

    snap = engine.step()
    assert len(set(snap.robot_positions.values())) == 3
    assert snap.collisions_resolved == 2
    assert r1.position == (1, 2)
    assert r2.status == RobotStatus.WAITING
    assert r3.status == RobotStatus.WAITING


def test_head_on_movement_conflict_and_resume() -> None:
    warehouse = Warehouse(
        width=5,
        height=3,
        shelves=[
            Shelf(shelf_id="S-1", position=(1, 4)),
            Shelf(shelf_id="S-2", position=(1, 0)),
        ],
        packing_stations=[PackingStation(station_id="PS-1", position=(2, 2))],
    )
    warehouse.place_product("P-1", (1, 4))
    warehouse.place_product("P-2", (1, 0))

    controller = FleetController(
        warehouse=warehouse,
        pathfinder=AStarPathfinder(),
        task_assigner=FirstAvailableTaskAssigner(),
        collision_avoidance=PriorityCollisionAvoidance(),
        deadlock_wait_threshold=2,
    )
    engine = SimulationEngine(
        warehouse=warehouse,
        controller=controller,
        config=SimulationConfig(num_robots=2, max_steps=40, auto_generate_tasks=False),
    )
    engine.robots = [
        Robot(robot_id="R-1", position=(1, 1)),
        Robot(robot_id="R-2", position=(1, 3)),
    ]
    engine.add_task(
        Task(task_id="T-1", product_id="P-1", pickup_pos=(1, 4), dropoff_pos=(2, 2))
    )
    engine.add_task(
        Task(task_id="T-2", product_id="P-2", pickup_pos=(1, 0), dropoff_pos=(2, 2))
    )

    engine.run(steps=40)
    _assert_no_collisions(engine)
    assert engine.tasks["T-1"].status == TaskStatus.COMPLETED
    assert engine.tasks["T-2"].status == TaskStatus.COMPLETED


def test_robots_near_shelves_collect_and_deliver_safely() -> None:
    warehouse = Warehouse(
        width=6,
        height=6,
        shelves=[
            Shelf(shelf_id="S-1", position=(1, 2)),
            Shelf(shelf_id="S-2", position=(1, 3)),
            Shelf(shelf_id="S-3", position=(3, 2)),
        ],
        packing_stations=[PackingStation(station_id="PS-1", position=(5, 5))],
    )
    warehouse.place_product("P-1", (1, 2))
    warehouse.place_product("P-2", (1, 3))
    warehouse.place_product("P-3", (3, 2))

    engine = SimulationEngine(
        warehouse=warehouse,
        config=SimulationConfig(
            num_robots=3,
            max_steps=80,
            task_arrival_rate=1.0,
            random_seed=11,
            auto_generate_tasks=True,
        ),
    )
    engine.robots = [
        Robot(robot_id="R-1", position=(0, 2)),
        Robot(robot_id="R-2", position=(0, 3)),
        Robot(robot_id="R-3", position=(2, 2)),
    ]
    engine.run(steps=80)

    _assert_no_collisions(engine)
    stats = engine.get_statistics()
    assert stats["completed_tasks"] == 3
    assert stats["products_delivered"] == 3


def test_waiting_and_route_recalculation_around_blocker() -> None:
    # Wide enough for an alternative route around a stationary robot in the middle row
    warehouse = Warehouse(
        width=5,
        height=3,
        shelves=[Shelf(shelf_id="S-1", position=(1, 4))],
        packing_stations=[PackingStation(station_id="PS-1", position=(2, 4))],
    )
    warehouse.place_product("P-1", (1, 4))

    controller = FleetController(
        warehouse=warehouse,
        pathfinder=AStarPathfinder(),
        task_assigner=FirstAvailableTaskAssigner(),
        collision_avoidance=PriorityCollisionAvoidance(),
        deadlock_wait_threshold=2,
    )
    engine = SimulationEngine(
        warehouse=warehouse,
        controller=controller,
        config=SimulationConfig(num_robots=2, max_steps=30, auto_generate_tasks=False),
    )
    r1 = Robot(robot_id="R-1", position=(1, 0))
    # R-2 sits at (1, 1) and is collecting (stays in place for many ticks)
    r2 = Robot(
        robot_id="R-2",
        position=(1, 1),
        status=RobotStatus.COLLECTING,
        current_task_id="T-HOLD",
        collection_ticks=20,
        action_ticks_remaining=20,
    )
    engine.tasks["T-HOLD"] = Task(
        task_id="T-HOLD", pickup_pos=(1, 1), dropoff_pos=(2, 4), status=TaskStatus.ASSIGNED
    )
    engine.robots = [r1, r2]
    engine.add_task(
        Task(task_id="T-1", product_id="P-1", pickup_pos=(1, 4), dropoff_pos=(2, 4))
    )

    engine.run(steps=25)
    _assert_no_collisions(engine)
    assert controller.deadlock_recoveries >= 1
    assert any(e.action == "replan_route" and e.new_path_found for e in controller.deadlock_events)
    assert engine.tasks["T-1"].status == TaskStatus.COMPLETED


def test_deadlock_recovery_in_corridor_records_events() -> None:
    # 1-row corridor with an idle robot blocking the only path -> triggers sidestep_idle_robot
    warehouse = Warehouse(
        width=5,
        height=2,
        shelves=[Shelf(shelf_id="S-1", position=(0, 4))],
        packing_stations=[PackingStation(station_id="PS-1", position=(1, 4))],
    )
    warehouse.place_product("P-1", (0, 4))

    controller = FleetController(
        warehouse=warehouse,
        pathfinder=AStarPathfinder(),
        task_assigner=FirstAvailableTaskAssigner(),
        collision_avoidance=PriorityCollisionAvoidance(),
        deadlock_wait_threshold=2,
    )
    engine = SimulationEngine(
        warehouse=warehouse,
        controller=controller,
        config=SimulationConfig(num_robots=2, max_steps=20, auto_generate_tasks=False),
    )
    # R-1 at (0, 0) wants (0, 4); R-2 is idle at (0, 1) and we place obstacle at (1, 0)
    warehouse.place_obstacle((1, 0))
    engine.robots = [
        Robot(robot_id="R-1", position=(0, 0)),
        Robot(robot_id="R-2", position=(0, 1)),
    ]
    engine.add_task(
        Task(task_id="T-1", product_id="P-1", pickup_pos=(0, 4), dropoff_pos=(1, 4))
    )

    # First assign T-1 to R-1 explicitly via FirstAvailableTaskAssigner
    engine.run(steps=20)
    _assert_no_collisions(engine)
    assert controller.deadlock_recoveries >= 1
    assert len(controller.deadlock_events) >= 1
    assert engine.tasks["T-1"].status == TaskStatus.COMPLETED


def test_task_assignment_strategies_and_deterministic_tie_breaker() -> None:
    r1 = Robot(robot_id="R-1", position=(0, 0))
    r2 = Robot(robot_id="R-2", position=(0, 4))
    r3 = Robot(robot_id="R-3", position=(0, 2))

    # Nearest: R-2 is closest to (0, 5), R-1 and R-3 tie at distance 2 from (0, 1) -> R-1 wins
    t_far = Task(task_id="T-1", pickup_pos=(0, 5), dropoff_pos=(4, 4))
    t_tie = Task(task_id="T-2", pickup_pos=(0, 1), dropoff_pos=(4, 4))

    nearest = NearestTaskAssigner()
    nearest_pairs = nearest.assign([r3, r2, r1], [t_far, t_tie])
    assert nearest_pairs == [(r2, t_far), (r1, t_tie)]

    first = FirstAvailableTaskAssigner()
    first_pairs = first.assign([r1, r2, r3], [t_far, t_tie])
    assert first_pairs == [(r1, t_far), (r2, t_tie)]


def test_multi_robot_visualization_renders_paths_destinations_and_waiting() -> None:
    warehouse = Warehouse(
        width=6,
        height=6,
        shelves=[Shelf(shelf_id="S-1", position=(1, 4))],
        packing_stations=[PackingStation(station_id="PS-1", position=(5, 5))],
    )
    r1 = Robot(
        robot_id="R-1",
        position=(0, 0),
        destination=(1, 4),
        status=RobotStatus.MOVING_TO_PRODUCT,
    )
    r1.set_path([(0, 1), (0, 2), (0, 3), (0, 4), (1, 4)])
    r2 = Robot(
        robot_id="R-2",
        position=(2, 2),
        destination=(5, 5),
        status=RobotStatus.WAITING,
    )
    r2.set_path([(2, 3), (3, 3)])

    fig_mpl = WarehouseRenderer.render_matplotlib(warehouse, robots=[r1, r2])
    assert fig_mpl is not None

    fig_plotly = WarehouseRenderer.render_grid(warehouse, robots=[r1, r2])
    assert fig_plotly is not None
    trace_names = [t.name for t in fig_plotly.data if t.name]
    assert any("R-1 (moving_to_product)" in name for name in trace_names)
    assert any("R-2 (waiting)" in name for name in trace_names)
