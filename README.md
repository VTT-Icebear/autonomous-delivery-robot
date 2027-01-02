# Autonomous Delivery Robot Simulation (Collective Robotics Capstone — VGU)

A from-scratch Python 2D & 3D autonomous delivery robot simulation built **without any robotics, navigation, or SLAM libraries** (no ROS, no Gazebo, no built-in pathfinding). Every component — differential-drive kinematics, noisy wheel odometry, 24-ray range sensor & occupancy grid mapping, and 8-connected A\* planning with dynamic replanning — is implemented directly in Python + `numpy`.

> **Detailed Vietnamese walkthrough & demo Q&A guide:** see [docs/STUDY_GUIDE.md](docs/STUDY_GUIDE.md).

---

## Previews

| 2D Split-Screen Robotics Dashboard (`main.py` — Pygame) | 3D Studio + Live Mini-Map (`main_3d.py` — Ursina) |
| :---: | :---: |
| ![2D Split-Screen Dashboard](docs/preview_2d.png) | ![3D Studio View](docs/preview_3d.png) |

---

## Architecture & Strict Separation Rule

The ground-truth simulation (`TrueWorld`) is strictly isolated from the robot's internal belief (`Robot` + `planner.py`). Neither `robot.py` nor `planner.py` imports `world.py`, and neither ever sees hidden obstacles or `true_pose`.

```mermaid
flowchart LR
    subgraph TW["TrueWorld (world.py)"]
        WG["wall_grid (known walls)"]
        OG["obstacle_grid (random from seed)"]
        TP["true_pose"]
        STEP["step: FK + Collision"]
        RAY["cast_rays (24 rays)"]
        ENC["read_encoders (noisy)"]
    end

    subgraph RB["Robot Brain (robot.py + planner.py)"]
        EP["est_pose (R2 Odometry)"]
        RM["robot_map (R3 Occupancy Grid)"]
        AST["astar_plan (R4 A* 8-dir)"]
        CTRL["Follow path + local avoidance + IK"]
    end

    WG -- "copy at startup" --> RM
    ENC -- "vL_enc, vR_enc" --> EP
    RAY -- "rel_angle, distance, hit" --> RM
    RAY -- "latest scan" --> CTRL
    RAY -- "optional wall correction" --> EP
    EP --> RM
    EP --> AST
    RM --> AST
    AST --> CTRL
    EP --> CTRL
    CTRL -- "vL_cmd, vR_cmd" --> STEP
    STEP --> TP
```

### Project Structure

| File | Responsibility | Requirement |
| :--- | :--- | :---: |
| [`config.py`](config.py) | Physical constants in **metres & seconds** (pixel scale separated for rendering only) | Units & Rules |
| [`kinematics.py`](kinematics.py) | `Pose`, `wrap_angle`, `forward_kinematics` (Midpoint/RK2), `inverse_kinematics` (proportional scaling), `go_to_point_controller` | **R1** |
| [`world.py`](world.py) | `TrueWorld`: known building walls, deterministic seed-based obstacles, circle-grid collision, `read_encoders`, `cast_rays` | **R1 – R3** |
| [`grid.py`](grid.py) | Ray entry and exit distances for each crossed cell. Contains no map or sensor data. | **R3** |
| [`planner.py`](planner.py) | Self-written 8-connected A\* (`astar_plan`, Octile heuristic, strict no-corner-cutting) | **R4** |
| [`robot.py`](robot.py) | `Robot`: wheel odometry (`est_pose`), 3-state occupancy grid (`unknown`/`free`/`occupied`) with per-cell evidence counts and optional wall correction, replanning & control | **R2 – R4** |
| [`renderer.py`](renderer.py) | 2D Pygame Split-Screen Dashboard (True World + Robot's Map + 4-card telemetry dock) | **Demo 2D** |
| [`simulation.py`](simulation.py) | Shared sensor, map, planning and movement loop | **R1–R4** |
| [`main.py`](main.py) | Pygame event loop and display | **Demo 2D** |
| [`main_3d.py`](main_3d.py) | Optional 3D Ursina/Panda3D viewer reusing 100% of R1–R4 logic + live 2D mini-map HUD | **Demo 3D** |
| [`docs/STUDY_GUIDE.md`](docs/STUDY_GUIDE.md) | Detailed Vietnamese explanation of all math, algorithms, and demo Q&A | **Docs** |

---

## Quick Start

### 2D demo

Use Python 3.10–3.13. The commands below use an activated virtual environment.
On Windows activate with `.\.venv\Scripts\Activate.ps1`. On Linux or macOS use `source .venv/bin/activate`.

```sh
python -m venv .venv
# Activate the environment before continuing.
python -m pip install -r requirements.txt
python main.py --seed 42 --noise 0.01
```

### Optional 3D demo

Use Python 3.12 or 3.13 for Ursina 9. The 3D requirements include the 2D dependencies.

```sh
python -m pip install -r requirements-3d.txt
python main_3d.py --seed 42 --noise 0.01
```

## What to try

| Scenario | Arguments for either viewer | What to watch |
| --- | --- | --- |
| Normal delivery | `--seed 42 --noise 0.01` | A* replans as crates appear. Compare the two distances to G. |
| Ideal encoders | `--seed 42 --noise 0` | Both poses and rays refer to the same instant. |
| Blocked layout | `--seed 3 --noise 0` | The robot stops when its grid offers no route. |
| Drift demonstration | `--seed 42 --noise 0.06 --odometry-only` | Watch the gap between poses and the scan stop. Press **F** to repeat from the start with wall correction. |

Encoders predict the pose. By default, hits consistent with known walls refine it by averaging the predicted and observed values. The range sensor uses ideal geometry, so this correction can be unusually precise. Large drift can still make the robot match the wrong wall. **Drift** shows the current position error and **Peak** retains the largest error since reset. The robot never receives these display values.

`--odometry-only` disables pose correction. Both modes still use range readings for mapping and local avoidance. Two nearby hits can identify the face of a crate even if the estimated endpoints miss a grid line. An ambiguous hit cannot clear its own endpoint cell. When following A*, the robot steers away from close returns and checks its next wheel command against the latest scan. The 24 rays can miss thin corners, and a bad estimate can still put a crate in the wrong cell.

| Status | Meaning and recovery |
| --- | --- |
| `SCAN_STOP` | A measured point would be too close after the next step. The robot keeps scanning and can resume after a new plan or a clear reading. If it stays stopped, compare poses and press **F** to repeat with the other mode. |
| `POSE_INVALID` | The estimate is inside a known wall or outside the grid. Mapping and automatic motion stop. Use **R** to restart or drive clear with **WASD** and press **M** to replan. |
| `NO_PATH` | A* found no route on the robot's current map. A change in that map triggers a retry. |

`ARRIVED (EST.)` means the estimate is within 6 cm of the goal centre. Evaluation uses the actual centre distance and a 12 cm radius. Both thresholds are project choices. The true distance is for display and tests only.

## Reproduce the checks

```sh
python -m unittest -v
python evaluate.py --count 200 --noise 0 0.01 0.06 > results.csv
python evaluate.py --count 100 --noise 0.01 0.06 --odometry-only > encoder-only.csv
```

Each case runs until estimated arrival or 60 simulated seconds. A separate grid flood checks connectivity after the run. Compare `reachable`, `status`, `actual_m` and `within_12cm`. The column `hit_ticks` counts ticks with physical contact and `scan_stop_ticks` counts commands stopped by the scan, even if A* replans in that tick. Check both alongside actual arrivals. The 3D mini-map normally refreshes every four simulation ticks. Pausing, stepping, resetting or changing plans refreshes it immediately.

## Interactive Controls

| Key | Action |
| :--- | :--- |
| `Space` / `Enter` | Pause-Resume / Single-step **1 tick** while paused (for code walkthrough) |
| `R` / `N` | Reset episode (same seed) / Generate a new random seed |
| `F` | Switch wall correction on/off and restart in Auto. Keep the seed, noise level and pause state. Reset the encoder random sequence, map, path and drift history. |
| `+` / `-` / `0` | Increase / decrease encoder noise `α` / toggle ideal `0.00` |
| `L` | Toggle range-sensor rays |
| `M` | Toggle Autonomous A\* mode vs. Manual mode |
| `WASD` / `Arrows` | Manual differential-drive wheel control |
| `Left-Click` *(2D)* | Set a custom drive target on either map panel |
| `Drag` / `Scroll` / `C` *(3D)* | Orbit camera / Zoom / Cycle 4 cameras (`Orbit → Chase → Robot POV → Top-Down`) |
| `Esc` | Quit |
