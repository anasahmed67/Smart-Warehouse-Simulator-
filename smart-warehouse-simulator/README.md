<div align="center">

# Smart Warehouse Robot Simulator

**Discrete-Tick 2D Multi-Robot Fulfillment Simulation, Pathfinding & Analytics Platform**

[![Python](https://img.shields.io/badge/Python-3.11%2B-3776AB?style=for-the-badge&logo=python&logoColor=white)](https://www.python.org/)
[![Streamlit](https://img.shields.io/badge/Streamlit-1.32%2B-FF4B4B?style=for-the-badge&logo=streamlit&logoColor=white)](https://streamlit.io/)
[![Plotly](https://img.shields.io/badge/Plotly-5.20%2B-3F4F75?style=for-the-badge&logo=plotly&logoColor=white)](https://plotly.com/)
[![NumPy](https://img.shields.io/badge/NumPy-1.26%2B-013243?style=for-the-badge&logo=numpy&logoColor=white)](https://numpy.org/)
[![Pandas](https://img.shields.io/badge/Pandas-2.2%2B-150458?style=for-the-badge&logo=pandas&logoColor=white)](https://pandas.pydata.org/)
[![pytest](https://img.shields.io/badge/pytest-8.0%2B-0A9EDC?style=for-the-badge&logo=pytest&logoColor=white)](https://docs.pytest.org/)

[Overview](#overview) · [Features](#key-features) · [Architecture](#system-architecture) · [Quick Start](#installation--quick-start) · [Dashboard Guide](#dashboard--demonstration-guide) · [Experiments & Results](#experimental-results--analysis)

</div>

---

## <img src="https://api.iconify.design/lucide/boxes.svg?color=%230EA5E9" width="22" height="22" align="absmiddle" /> Overview

The **Smart Warehouse Robot Simulator** is a deterministic, discrete-tick 2D warehouse fulfillment simulation and analytics platform built in Python. Autonomous mobile robots (AMRs) navigate a grid-based warehouse floor, pick products from designated shelf locations, coordinate movement to prevent collisions and deadlocks, and deliver items to a packing station.

The platform separates a **zero-UI headless simulation core** from a **reproducible batch experiment runner** and a **5-page interactive Streamlit dashboard** featuring a 60 FPS HTML5 Canvas renderer.

### Problem Statement & Objectives

Modern automated fulfillment centers must coordinate multiple AMRs operating concurrently in constrained aisle networks. While scaling fleet size increases parallelism, it also introduces corridor contention, packing-station bottlenecks, and movement conflicts.

This project provides a deterministic environment to:
- Model a configurable 2D warehouse grid with shelves, products, obstacles, and packing stations.
- Benchmark **A\*** (Manhattan heuristic) against **Breadth-First Search (BFS)** pathfinding.
- Compare **First Available** and **Nearest Available** task-allocation policies.
- Coordinate multi-robot movement via centralized priority-based collision avoidance and deadlock recovery.
- Quantify operational KPIs (completion time, throughput, delivery duration, utilization, waiting time, distance travelled) across interactive runs and multi-seed experiment suites.

---

## <img src="https://api.iconify.design/lucide/layers.svg?color=%230EA5E9" width="22" height="22" align="absmiddle" /> Key Features

| Domain | Capabilities |
|---|---|
| **Simulation Engine** | Pure Python/NumPy discrete-tick engine (`simulation/`) decoupled from UI state; supports random warehouse generation (`Warehouse.generate_random`) and JSON loading (`Warehouse.from_json`) with accessibility verification. |
| **Pathfinding** | Pluggable `AStarPathfinder` (Manhattan heuristic) and `BFSPathfinder`, instrumented with node-exploration counts and execution-time telemetry. |
| **Task Allocation** | `FirstAvailableTaskAssigner` (FIFO queue pairing) and `NearestTaskAssigner` (greedy Manhattan distance with deterministic `robot_id` tie-breaking). |
| **Conflict Resolution** | `PriorityCollisionAvoidance` handling vertex conflicts, stationary-robot occupation, and head-on swaps, paired with `FleetController` deadlock recovery (rerouting, idle sidestepping, yield sidestepping). |
| **Interactive Dashboard** | 5-page Streamlit application with a zero-blink 60 FPS HTML5 Canvas (`live_canvas.py`), Demonstration Mode, Quick Comparison, live telemetry, and Plotly analytics. |
| **Batch Experiments & Export** | Multi-seed `ExperimentRunner` generating reproducible CSV, JSON, and Markdown reports in `data/experiments/`, plus programmatic CSV/JSON exports via `FleetComparison`. |

---

## <img src="https://api.iconify.design/lucide/network.svg?color=%230EA5E9" width="22" height="22" align="absmiddle" /> System Architecture

```mermaid
flowchart LR
    UI["Streamlit Dashboard\n(app.py / visualization/)"] --> Engine["SimulationEngine\n(simulation/)"]
    Exp["Batch Runner\n(experiments/)"] --> Engine
    Engine --> Controller["FleetController\n(simulation/controller.py)"]
    Controller --> Algo["Algorithms\n(A*, BFS, Task Assigners,\nCollision Avoidance)"]
    Engine --> Analytics["Analytics & Export\n(MetricsCalculator,\nStatisticsAnalyzer,\nFleetComparison)"]
    Analytics --> UI
    Exp --> Data["Reports & Configs\n(data/experiments/)"]
```

### Module Breakdown

1. **`simulation/` — Simulation Core**: Discrete-step engine (`SimulationEngine`, `FleetController`, `Warehouse`, `Robot`, `TaskManager`) with zero UI dependencies.
2. **`algorithms/` — Decision & Routing**: Pathfinding (`AStarPathfinder`, `BFSPathfinder`), task assignment (`FirstAvailableTaskAssigner`, `NearestTaskAssigner`), and movement coordination (`PriorityCollisionAvoidance`).
3. **`analytics/` — Telemetry & KPIs**: `MetricsCalculator` (`SimulationMetrics`), `StatisticsAnalyzer` (robot and tick-log DataFrames), and `FleetComparison` (scenario comparison and CSV/JSON export).
4. **`experiments/` — Reproducible Benchmarking**: `ExperimentRunner` executes multi-seed Primary, Secondary, and Third experiment suites and writes outputs to `data/experiments/`.
5. **`visualization/` & `app.py` — Presentation Layer**: `DashboardApp`, `live_canvas.py` (60 FPS HTML5 Canvas), `WarehouseRenderer` (Plotly/Matplotlib), and `ChartBuilder`.

---

## <img src="https://api.iconify.design/lucide/cpu.svg?color=%230EA5E9" width="22" height="22" align="absmiddle" /> Technology Stack

| Layer | Technology | Version |
|---|---|---|
| **Runtime** | Python | `3.11+` |
| **Web Dashboard** | Streamlit | `>= 1.32.0` |
| **Interactive Charts** | Plotly | `>= 5.20.0` |
| **Static Plotting** | Matplotlib | `>= 3.8.0` |
| **Data & Numerics** | NumPy, Pandas | `>= 1.26.0`, `>= 2.2.0` |
| **Test Suite** | pytest | `>= 8.0.0` |

---

## <img src="https://api.iconify.design/lucide/folder-tree.svg?color=%230EA5E9" width="22" height="22" align="absmiddle" /> Project Structure

```text
smart-warehouse-simulator/
├── app.py                                      # Streamlit application entry point
├── pytest.ini                                  # Pytest configuration
├── requirements.txt                            # Python dependencies
├── README.md                                   # Project documentation
├── .streamlit/
│   └── config.toml                             # Streamlit theme and server settings
├── simulation/
│   ├── __init__.py
│   ├── warehouse.py                            # 2D grid, shelves, products, stations, obstacles
│   ├── robot.py                                # Robot state, movement, telemetry counters
│   ├── task.py                                 # Task lifecycle and TaskManager
│   ├── controller.py                           # FleetController (dispatch, routing, deadlocks)
│   └── engine.py                               # SimulationEngine, snapshots, tick logs
├── algorithms/
│   ├── __init__.py
│   ├── astar.py                                # A* pathfinding + PathfindingResult
│   ├── bfs.py                                  # BFS pathfinding
│   ├── task_assignment.py                      # FirstAvailable & NearestTaskAssigner
│   └── collision_avoidance.py                  # PriorityCollisionAvoidance & DeadlockEvent
├── analytics/
│   ├── __init__.py
│   ├── metrics.py                              # SimulationMetrics & MetricsCalculator
│   ├── statistics.py                           # StatisticsAnalyzer & DataFrame builders
│   └── comparison.py                           # Pathfinding/Fleet comparison & CSV/JSON export
├── experiments/
│   ├── __init__.py
│   ├── scenarios.py                            # ExperimentScenario & ExperimentSuiteConfig
│   └── run_experiments.py                      # Headless batch experiment runner
├── visualization/
│   ├── __init__.py
│   ├── live_canvas.py                          # Zero-blink 60 FPS HTML5 Canvas renderer
│   ├── warehouse_view.py                       # Plotly & Matplotlib grid renderers
│   ├── charts.py                               # Plotly performance & comparison charts
│   └── dashboard.py                            # 5-page Streamlit DashboardApp
├── data/
│   ├── warehouse_config.json                   # Default 20x15 warehouse configuration
│   └── experiments/
│       ├── experiment_config.json              # Saved experiment suite parameters
│       ├── interpretation.md                   # Generated experiment summary
│       ├── primary_runs.csv                    # Fleet scaling per-seed runs
│       ├── primary_summary.csv                 # Fleet scaling aggregated summary
│       ├── secondary_pathfinding_runs.csv      # BFS vs A* per-seed runs
│       ├── secondary_pathfinding_summary.csv   # BFS vs A* aggregated summary
│       ├── third_strategy_runs.csv             # Strategy per-seed runs
│       └── third_strategy_summary.csv          # Strategy aggregated summary
└── tests/
    ├── test_analytics.py
    ├── test_collision.py
    ├── test_dashboard.py
    ├── test_experiments.py
    ├── test_multi_robot.py
    ├── test_pathfinding.py
    ├── test_qa_audit.py
    ├── test_robot.py
    ├── test_task_management.py
    └── test_warehouse.py
```

---

## <img src="https://api.iconify.design/lucide/terminal.svg?color=%230EA5E9" width="22" height="22" align="absmiddle" /> Installation & Quick Start

### Prerequisites
- Python **3.11+** installed on Windows.

### Setup (PowerShell)

```powershell
# 1. Navigate to the project directory
cd smart-warehouse-simulator

# 2. Create a virtual environment
python -m venv .venv

# 3. Activate the virtual environment (PowerShell)
.\.venv\Scripts\Activate.ps1

# 4. Install dependencies
pip install -r requirements.txt

# 5. Verify the installation with the test suite
pytest -v
```

> [!NOTE]
> If using Command Prompt (`cmd.exe`) instead of PowerShell, activate the environment with `.venv\Scripts\activate.bat`.

### Running the Application

```powershell
# Launch the interactive 5-page Streamlit dashboard
streamlit run app.py
```

### Running Batch Experiments (Headless)

```powershell
# Regenerate all multi-seed experimental CSVs and summaries in data/experiments/
python -m experiments.run_experiments
```

---

## <img src="https://api.iconify.design/lucide/monitor.svg?color=%230EA5E9" width="22" height="22" align="absmiddle" /> Dashboard & Demonstration Guide

The Streamlit dashboard is organized into five interactive pages accessible from the sidebar:

1. **Simulation Control Center**
   - Click **Load Demo Scenario** in the Demonstration Mode bar to initialize a **15x15** warehouse with **25** shelves, **25** products, **30** prepared collection tasks, **3** robots (`R-1` to `R-3`), **A\*** pathfinding, and **Nearest Available** task assignment.
   - Use **Start Simulation**, **Pause Simulation**, **Resume Simulation**, **Reset Simulation**, or **Run Until Completion** to observe robots following dotted planned paths toward blue product markers and delivering to the green `PS` packing station.
   - Click **Quick Comparison (1 vs 3 vs 5 Robots)** to execute live benchmarks across 1, 3, and 5 robots on the Demo Scenario and view Completion Time and Throughput comparisons.
2. **Performance Analytics**
   - Inspect KPI cards and Plotly visualizations for *Tasks Completed Over Time*, *Average Delivery Time*, *Robot Utilization*, *Distance Travelled*, *Waiting Time*, and *Tasks Completed per Robot*.
3. **Scenario Comparison**
   - Save custom simulation runs via **Save Current Scenario**, select a baseline, and evaluate side-by-side metrics with best-metric highlights and percentage improvements.
4. **Robot Monitoring**
   - View the fleet telemetry table, select any individual robot (`R-1`, `R-2`, etc.), and inspect its distance/waiting timeline and assigned task history.
5. **Experimental Results**
   - Review multi-seed experiment tables and charts, or click **Run / Re-Run Suite** to regenerate reports in `data/experiments/`. Programmatic exports are also available via `FleetComparison.export_csv`, `FleetComparison.export_tick_logs_csv`, and `FleetComparison.export_scenario_config_json`.

---

## <img src="https://api.iconify.design/lucide/compass.svg?color=%230EA5E9" width="22" height="22" align="absmiddle" /> Core Algorithms & Mechanics

<details>
<summary><strong>Pathfinding Algorithms</strong> — <code>AStarPathfinder</code> &amp; <code>BFSPathfinder</code></summary>

- **Breadth-First Search (`BFSPathfinder`)**: Explores reachable grid cells level-by-level to guarantee shortest unweighted paths.
- **A\* Search (`AStarPathfinder`)**: Uses a Manhattan distance heuristic (`|r1 - r2| + |c1 - c2|`) to prioritize nodes closer to the target, finding optimal paths while exploring significantly fewer nodes than BFS.

</details>

<details>
<summary><strong>Task Assignment Policies</strong> — <code>FirstAvailableTaskAssigner</code> &amp; <code>NearestTaskAssigner</code></summary>

- **First Available (`FirstAvailableTaskAssigner`)**: Pairs pending tasks in queue order with available robots in order.
- **Nearest Available (`NearestTaskAssigner`)**: Greedily assigns each pending task to the closest available robot by Manhattan distance, breaking ties deterministically by `robot_id`.

</details>

<details>
<summary><strong>Collision Avoidance &amp; Deadlock Recovery</strong> — <code>PriorityCollisionAvoidance</code></summary>

`PriorityCollisionAvoidance` resolves multi-robot movement conflicts before each tick is applied:
1. **Priority Ordering**: Waiting robots (`consecutive_waits`, then `wait_steps`), followed by robots carrying a product to the packing station, with `robot_id` tie-breaking.
2. **Conflict Rules**:
   - No mover may enter a cell occupied by a staying robot.
   - Vertex conflicts (multiple robots targeting the same cell) grant the cell to the highest-priority robot and hold others.
   - Head-on swap conflicts (`A -> B` and `B -> A`) hold the lower-priority robot.
3. **Deadlock Recovery**: When a robot waits for `deadlock_wait_threshold` consecutive ticks, `FleetController` attempts route recalculation around occupied cells, idle-robot sidestepping, or yield sidestepping.

</details>

<details>
<summary><strong>Operational KPIs</strong> — <code>MetricsCalculator.compute(engine)</code></summary>

- **Completed / Pending / Failed Tasks** and **Task Completion Rate (%)**
- **Average Delivery Time** (ticks from task assignment to delivery completion)
- **Throughput** (tasks/tick and tasks per 100 ticks) and **Tasks per Minute** (at 60 ticks/min)
- **Robot Utilization (%)**: `(total_active_time / (num_robots * total_simulation_time)) * 100`
- **Total &amp; Average Distance Travelled**, **Average Waiting Time**, **Collision Avoidance Events**, and **Deadlock Recovery Events**

</details>

---

## <img src="https://api.iconify.design/lucide/bar-chart-3.svg?color=%230EA5E9" width="22" height="22" align="absmiddle" /> Experimental Results & Analysis

Configured in `data/experiments/experiment_config.json`: **15x15** warehouse, **50** shelves, **50** products, `collection_ticks=2`, `delivery_ticks=2`, `max_steps=2500`, evaluated across **5** seeds (`42, 101, 202, 303, 404`).

### 1. Primary Experiment: Fleet Size Scaling (Mean over 5 Seeds, A\* + Nearest Available)

| Scenario | Robots | Mean Duration (ticks) | Mean Throughput (tasks/100 ticks) | Mean Avg Delivery (ticks) | Mean Utilization (%) | Mean Wait Time (ticks) |
|---|---:|---:|---:|---:|---:|---:|
| Scenario A | 1 | 1201.8 | 4.1606 | 23.036 | 100.0000 | 0.0000 |
| Scenario B | 2 | 736.0 | 6.7940 | 28.276 | 89.7197 | 72.1000 |
| Scenario C | 3 | 548.6 | 9.1202 | 31.324 | 84.4856 | 75.8667 |
| **Scenario D** | **4** | **442.8** | **11.3030** | **33.372** | **80.9444** | **72.1000** |
| Scenario E | 5 | 807.2 | 10.8053 | 34.8586 | 65.9750 | 345.3600 |

> [!IMPORTANT]
> **Optimal Fleet Size & Congestion Threshold**: **Scenario D (4 robots)** completed the 50-product workload fastest at **442.8 ticks** (63.2% faster than 1 robot) with peak throughput (**11.30 tasks / 100 ticks**). Scaling to 5 robots increased mean waiting time from **72.1** to **345.36 ticks**, degrading mean duration to **807.2 ticks** due to corridor and packing-station contention.

### 2. Secondary Experiment: BFS vs. A\* Pathfinding

| Algorithm | Mean Execution Time (ms) | Mean Nodes Explored | Mean Path Length (steps) | Success Rate (%) |
|---|---:|---:|---:|---:|
| BFS | 314.6791 | 88.82 | 12.0 | 100.0 |
| **A\*** | **144.2200** | **27.25** | **12.0** | **100.0** |

- Both algorithms achieved **100.0%** success and identical **12.0-step** mean path lengths, while **A\*** explored **69.3% fewer nodes** (27.25 vs. 88.82) in **54.2% less time** (144.22 ms vs. 314.68 ms).

### 3. Third Experiment: Task Allocation Policies (4 Robots)

| Strategy | Mean Completion Time (ticks) | Mean Avg Delivery (ticks) | Mean Total Distance (cells) | Mean Utilization (%) | Mean Workload Std |
|---|---:|---:|---:|---:|---:|
| **First Available** | **438.8** | **32.916** | **1328.0** | 80.5864 | **1.0708** |
| Nearest Available | 442.8 | 33.372 | 1346.0 | **80.9444** | 1.2204 |

---

## <img src="https://api.iconify.design/lucide/alert-triangle.svg?color=%230EA5E9" width="22" height="22" align="absmiddle" /> Limitations & Future Roadmap

### Current Limitations
- **Single-Cell Shelf Goal Semantics**: Robots step onto the target shelf cell (`allow_goal`) during pickup rather than stopping in an adjacent aisle cell.
- **2D Discrete Grid**: Movement is 4-directional at uniform speed (1 cell/tick) without continuous kinematics or battery/charging modeling.
- **Single Packing Station Contention**: All deliveries converge on one packing station in default/experimental layouts, creating a bottleneck at higher robot counts.

### Planned Improvements
- Adjacent-aisle pickup positioning so robots never enter shelf cells.
- Multi-packing-station routing and dynamic load balancing.
- Reservation-table / windowed space-time A\* pathfinding to reduce corridor deadlocks at high fleet densities.
- Battery capacity and charging-station scheduling.
