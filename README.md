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
        CTRL["go_to_point + IK (R1)"]
    end

    WG -- "copy at startup" --> RM
    ENC -- "vL_enc, vR_enc" --> EP
    RAY -- "rel_angle, distance, hit" --> RM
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
| [`planner.py`](planner.py) | Self-written 8-connected A\* (`astar_plan`, Octile heuristic, strict no-corner-cutting) | **R4** |
| [`robot.py`](robot.py) | `Robot`: wheel odometry (`est_pose`), 3-state occupancy grid (`unknown`/`free`/`occupied`) with symmetric log-odds filter, replanning & control | **R2 – R4** |
| [`renderer.py`](renderer.py) | 2D Pygame Split-Screen Dashboard (True World + Robot's Map + 4-card telemetry dock) | **Demo 2D** |
| [`main.py`](main.py) | 2D entry point with explicit 1-tick loop: `SENSE → UPDATE BELIEF → PLAN → ACT → RENDER` | **Demo 2D** |
| [`main_3d.py`](main_3d.py) | Optional 3D Ursina/Panda3D viewer reusing 100% of R1–R4 logic + live 2D mini-map HUD | **Demo 3D** |
| [`docs/STUDY_GUIDE.md`](docs/STUDY_GUIDE.md) | Detailed Vietnamese explanation of all math, algorithms, and demo Q&A | **Docs** |

---

## Quick Start

### 1. Create a virtual environment and install dependencies (Python 3.10–3.13)

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
```

### 2. Run the simulation

**2D Split-Screen Dashboard (recommended for demo inspection):**
```powershell
.\.venv\Scripts\python.exe main.py --seed 42 --noise 0.01
```

**3D Ursina Viewer (same R1–R4 engine, 4 camera views + live 2D mini-map):**
```powershell
.\.venv\Scripts\python.exe main_3d.py --seed 42 --noise 0.01
```

---

## Useful Demo Scenarios

| Scenario | Command | What to Observe |
| :--- | :--- | :--- |
| **Clean autonomous run (1% realistic noise)** | `python main.py --seed 7 --noise 0.01` | Smooth obstacle discovery, replanning, visible slight drift, reaches `GOAL_REACHED`. |
| **Ideal odometry baseline (`noise = 0`)** | `python main.py --seed 42 --noise 0` | Zero drift, 0 collisions, clear live replanning around newly detected crates. |
| **No-path detection (`NO PATH!`)** | `python main.py --seed 3 --noise 0` | Explores blocked doorways, detects no path exists, stops cleanly with `vL = vR = 0`. |
| **Odometry-drift failure case** | `python main.py --seed 42 --noise 0.06` | Accumulated heading/position drift causes shifted ray projections ("phantom walls"), misleading A\*. |

---

## Interactive Controls

| Key | Action |
| :--- | :--- |
| `Space` / `Enter` | Pause-Resume / Single-step **1 tick** while paused (for code walkthrough) |
| `R` / `N` | Reset episode (same seed) / Generate a new random seed |
| `+` / `-` / `0` | Increase / decrease encoder noise `α` / toggle ideal `0.00` |
| `L` | Toggle range-sensor rays |
| `M` | Toggle Autonomous A\* mode vs. Manual mode |
| `WASD` / `Arrows` | Manual differential-drive wheel control |
| `Left-Click` *(2D)* | Set a custom drive target on either map panel |
| `Drag` / `Scroll` / `C` *(3D)* | Orbit camera / Zoom / Cycle 4 cameras (`Orbit → Chase → Robot POV → Top-Down`) |
| `Esc` | Quit |
