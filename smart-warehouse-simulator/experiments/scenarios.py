"""Parameterized scenario definitions for batch warehouse experiments."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path


@dataclass(frozen=True)
class ExperimentScenario:
    """Defines a single reproducible simulation experiment configuration."""

    name: str
    config_path: Path | None = None
    num_robots: int = 1
    algorithm: str = "astar"
    strategy: str = "nearest"
    max_steps: int = 2500
    num_tasks: int = 50
    random_seed: int = 42
    width: int = 15
    height: int = 15
    num_shelves: int = 50
    num_products: int = 50
    collection_ticks: int = 2
    delivery_ticks: int = 2


@dataclass(frozen=True)
class ExperimentSuiteConfig:
    """Reproducible configuration for Primary, Secondary, and Third experiments."""

    width: int = 15
    height: int = 15
    num_shelves: int = 50
    num_products: int = 50
    robot_counts: tuple[int, ...] = (1, 2, 3, 4, 5)
    scenario_ids: tuple[str, ...] = (
        "Scenario A",
        "Scenario B",
        "Scenario C",
        "Scenario D",
        "Scenario E",
    )
    seeds: tuple[int, ...] = (42, 101, 202, 303, 404)
    max_steps: int = 2500
    collection_ticks: int = 2
    delivery_ticks: int = 2
    third_experiment_robots: int = 4
    task_arrival_rate: float = 1.0


def default_fleet_scaling_scenarios(config_path: Path | None = None) -> list[ExperimentScenario]:
    """Generate baseline scenarios evaluating fleet sizes from 1 to 5 robots."""
    labels = ("Scenario A", "Scenario B", "Scenario C", "Scenario D", "Scenario E")
    return [
        ExperimentScenario(
            name=f"{label}: {n} Robot{'s' if n > 1 else ''}",
            config_path=config_path,
            num_robots=n,
        )
        for label, n in zip(labels, (1, 2, 3, 4, 5))
    ]
