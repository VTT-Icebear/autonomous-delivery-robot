# Autonomous Delivery Robot Simulation (Collective Robotics Capstone — VGU)

The robot drives to a goal using wheel encoders, a 24-ray range sensor and its own occupancy grid. It replans with an 8-connected A\* search when a newly detected crate blocks its route. An optional extended Kalman filter (EKF) uses known walls to correct wheel odometry. All four tasks and the filter are implemented in Python and NumPy. The 2D and 3D viewers share one simulation loop.

> **Detailed Vietnamese walkthrough & demo Q&A guide:** see [docs/STUDY_GUIDE.md](docs/STUDY_GUIDE.md).

---

## Previews

| 2D Split-Screen Robotics Dashboard (`main.py` — Pygame) | 3D Studio + Live Mini-Map (`main_3d.py` — Ursina) |
| :---: | :---: |
| ![2D Split-Screen Dashboard](docs/preview_2d.png) | ![3D Studio View](docs/preview_3d.png) |

---

## Architecture & Strict Separation Rule

The simulator gives the robot the start pose, the goal cell and a copy of the building walls. Each step supplies wheel readings, the configured encoder noise level and range readings. The robot never receives the random crate layout, the actual noise samples or the true pose after startup. Only the simulator, viewers and evaluator have access to ground truth.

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

    subgraph RB["Robot (robot.py, ekf.py, planner.py)"]
        EP["Wheel odometry (R2)"]
        EKF["Optional wall EKF"]
        EST["Estimated pose"]
        RM["robot_map (R3 Occupancy Grid)"]
        AST["astar_plan (R4 A* 8-dir)"]
        CTRL["Follow path + local avoidance + IK"]
    end

    WG -- "copy at startup" --> RM
    ENC -- "measurements" --> EP
    EP -- "prediction" --> EKF
    EP -- "odometry only" --> EST
    WG -- "copy at startup" --> EKF
    RM -- "previously mapped obstructions" --> EKF
    RAY -- "wall candidates" --> EKF
    EKF -- "corrected pose" --> EST
    RAY -- "rel_angle, distance, hit" --> RM
    RAY -- "latest scan" --> CTRL
    EST --> RM
    EST --> AST
    RM --> AST
    AST --> CTRL
    EST --> CTRL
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
| [`ekf.py`](ekf.py) | Motion uncertainty, predicted wall ranges, Jacobians and joint pose correction | **R2 extension** |
| [`renderer.py`](renderer.py) | 2D Pygame Split-Screen Dashboard (True World + Robot's Map + 4-card telemetry dock) | **Demo 2D** |
| [`simulation.py`](simulation.py) | Shared sensor, map, planning and movement loop | **R1–R4** |
| [`evaluate.py`](evaluate.py) | Headless runs, connectivity check and trajectory errors | **Evaluation** |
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
| Drift demonstration | `--seed 42 --noise 0.06 --odometry-only` | Watch the pose error grow until the scan stops the robot. Press **F** to repeat from the start with the EKF. |

### How the robot uses walls

The default mode implements the two stages of the EKF in lecture 6, slides 35–38. First, wheel readings predict the position, heading and uncertainty. Next, the robot compares measured ranges with the distances it expects to known walls. The Kalman gain determines how much the estimate changes. A mapped crate can block a wall observation. Only the original building walls serve as landmarks.

**EKF RAYS** counts the readings selected for the latest filter update, out of 24 sensor rays. With no usable wall the prediction stands. **Drift** shows the current position error and **Peak** retains the maximum since reset. The robot never receives these display values. The simulated ranges use ideal geometry. A long corridor gives little information about motion along the corridor, and large drift can still lead to a wrong match.

`--odometry-only` disables pose correction. Both modes still use range readings for mapping and local avoidance. Two nearby hits can identify the face of a crate even if the estimated endpoints miss a grid line. An ambiguous hit cannot clear its own endpoint cell. When following A*, the robot steers away from close returns and checks its next wheel command against the latest scan. The 24 rays can miss thin corners, and a bad estimate can still put a crate in the wrong cell.

| Status | Meaning and recovery |
| --- | --- |
| `SCAN_STOP` | A range reading blocks the next step. The robot keeps scanning. If the first leg gets stuck near a corner after skipping the start cell centre, the robot can plan again through that centre. If it stays stopped, compare poses and press **F** to repeat with the other mode. |
| `POSE_INVALID` | The estimate is inside a known wall or outside the grid. Mapping and automatic motion stop. Use **R** to restart or drive clear with **WASD** and press **M** to replan. |
| `NO_PATH` | A* found no route on the robot's current map. A change in that map triggers a retry. |

`ARRIVED (EST.)` means the estimate is within 6 cm of the goal centre. Evaluation uses the actual centre distance and a 12 cm radius. Both thresholds are project choices. The true distance is for display and tests only.

## Reproduce the checks

```sh
python -m unittest -v
python evaluate.py --count 200 --noise 0 0.01 0.06 > results.csv
python evaluate.py --count 100 --noise 0.01 0.06 --odometry-only > encoder-only.csv
python evaluate.py --first 400 --count 100 --noise 0.01 0.06 0.25 > additional-seeds.csv
```

Each case runs until estimated arrival or 60 simulated seconds. An independent grid flood checks connectivity after the run. For a successful delivery on a reachable map, check all three conditions together. The status must be `GOAL_REACHED`, the real centre distance must be within 12 cm (`within_12cm=1`) and `hit_ticks` must be zero. A disconnected map should end in `NO_PATH`.

The evaluator measures error after every simulated step. `pos_rmse_m` is the root mean square of the position error in metres. `yaw_rmse_deg` uses the shortest angle difference in degrees. `peak_drift_m` records the worst position error. `scan_stop_ticks` counts commands stopped by the scan, even when A\* replans in that tick. `false_cells` counts free cells still marked occupied at the end.

For a corner case, run `python evaluate.py --first 395 --count 1 --noise 0.01`. A single scan stop can occur during a successful delivery. Compare the stop count with the final status, real goal distance and contact count.

The 3D mini-map normally refreshes every four simulation ticks. Pausing, stepping, resetting or changing plans refreshes it immediately.

## Interactive Controls

| Key | Action |
| :--- | :--- |
| `Space` / `Enter` | Pause-Resume / Single-step **1 tick** while paused (for code walkthrough) |
| `R` / `N` | Reset episode (same seed) / Generate a new random seed |
| `F` | Switch between EKF and wheel odometry and restart in Auto. Keep the seed, noise level and pause state. Reset the filter, encoder random sequence, map, path and drift history. |
| `+` / `-` / `0` | Increase / decrease encoder noise `α` / toggle ideal `0.00` |
| `L` | Toggle range-sensor rays |
| `M` | Toggle Autonomous A\* mode vs. Manual mode |
| `WASD` / `Arrows` | Manual differential-drive wheel control |
| `Left-Click` *(2D)* | Set a custom drive target on either map panel |
| `Drag` / `Scroll` / `C` *(3D)* | Orbit camera / Zoom / Cycle 4 cameras (`Orbit → Chase → Robot POV → Top-Down`) |
| `Esc` | Quit |
