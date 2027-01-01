"""Robot agent (R2 Odometry, R3 Occupancy Grid Mapping, R4 A* Path Planning & Replanning).

STRICT SEPARATION RULE:
- Notice this module does NOT import `world.py` and NEVER receives `TrueWorld` or `true_pose`.
- At initialization, the robot receives ONLY `start_pose`, `goal_cell`, and a copy of `known_walls`.
- Every tick, it updates its belief (`est_pose`, `robot_map`) strictly from sensor data,
  plans on `robot_map`, and drives from `est_pose`.
"""

from __future__ import annotations

import math
from typing import Protocol, Sequence

import numpy as np

import config
from kinematics import (
    Pose,
    forward_kinematics,
    go_to_point_controller,
    inverse_kinematics,
)
from planner import astar_plan, path_is_blocked, path_length_metres


class RayMeasurement(Protocol):
    """Minimal protocol for a single egocentric range reading (no TrueWorld import needed)."""

    rel_angle: float
    distance: float
    hit: bool


class Robot:
    """Autonomous delivery robot maintaining odometry (R2), map (R3), and A* planner (R4)."""

    def __init__(
        self,
        start_pose: Pose,
        goal_cell: tuple[int, int],
        known_walls: np.ndarray,
    ) -> None:
        self.rows, self.cols = known_walls.shape
        self.cell_size = config.CELL_SIZE
        self.goal_cell: tuple[int, int] = goal_cell
        self.goal_xy: tuple[float, float] = self._cell_to_world(*goal_cell)

        # Known building walls (prior knowledge given by the assignment)
        self.known_walls: np.ndarray = known_walls.astype(np.uint8).copy()

        # R2: Estimated pose updated strictly via wheel odometry
        self.est_pose: Pose = Pose(start_pose.x, start_pose.y, start_pose.theta)
        self.last_v_l_enc: float = 0.0
        self.last_v_r_enc: float = 0.0

        # R3: 3-state occupancy grid (CELL_UNKNOWN = -1, CELL_FREE = 0, CELL_OCCUPIED = 1)
        # Plus a lightweight symmetric log-odds evidence counter [-10, +10] per cell so brief
        # grazing rays don't cause single-tick flickering while still marking real obstacles quickly.
        self.robot_map: np.ndarray = self._init_occupancy_grid()
        self._evidence: np.ndarray = np.zeros((self.rows, self.cols), dtype=np.int8)
        self.last_rays: list[RayMeasurement] = []
        self._map_changed_since_plan: bool = True

        # R4: A* Path Planning & Replanning state
        self.path_cells: list[tuple[int, int]] = []
        self.path_world: list[tuple[float, float]] = []
        self.waypoint_idx: int = 0
        self.replan_count: int = 0
        self.last_replan_reason: str = "Waiting to plan"
        self.status: str = "NAVIGATING"  # NAVIGATING | GOAL_REACHED | NO_PATH

    def _init_occupancy_grid(self) -> np.ndarray:
        """Start with all cells UNKNOWN, then mark the known walls as OCCUPIED."""
        grid = np.full((self.rows, self.cols), config.CELL_UNKNOWN, dtype=np.int8)
        grid[self.known_walls == 1] = config.CELL_OCCUPIED
        return grid

    def _world_to_cell(self, x: float, y: float) -> tuple[int, int]:
        return int(math.floor(x / self.cell_size)), int(math.floor(y / self.cell_size))

    def _cell_to_world(self, col: int, row: int) -> tuple[float, float]:
        return (col + 0.5) * self.cell_size, (row + 0.5) * self.cell_size

    def _in_bounds(self, col: int, row: int) -> bool:
        return 0 <= col < self.cols and 0 <= row < self.rows

    def reset(
        self,
        start_pose: Pose,
        goal_cell: tuple[int, int] | None = None,
        known_walls: np.ndarray | None = None,
    ) -> None:
        """Reset odometry belief, occupancy map, and planner state."""
        if known_walls is not None:
            self.known_walls = known_walls.astype(np.uint8).copy()
            self.rows, self.cols = self.known_walls.shape
        if goal_cell is not None:
            self.goal_cell = goal_cell
            self.goal_xy = self._cell_to_world(*goal_cell)

        self.est_pose = Pose(start_pose.x, start_pose.y, start_pose.theta)
        self.last_v_l_enc = 0.0
        self.last_v_r_enc = 0.0
        self.robot_map = self._init_occupancy_grid()
        self._evidence = np.zeros((self.rows, self.cols), dtype=np.int8)
        self.last_rays = []
        self._map_changed_since_plan = True

        self.path_cells = []
        self.path_world = []
        self.waypoint_idx = 0
        self.replan_count = 0
        self.last_replan_reason = "Waiting to plan"
        self.status = "NAVIGATING"

    # -----------------------------------------------------------------------
    # R2: Wheel Odometry
    # -----------------------------------------------------------------------
    def update_odometry(
        self,
        v_l_enc: float,
        v_r_enc: float,
        dt: float = config.DT,
    ) -> Pose:
        """Dead-reckoning pose update from noisy wheel encoder readings."""
        self.last_v_l_enc = v_l_enc
        self.last_v_r_enc = v_r_enc
        self.est_pose = forward_kinematics(
            self.est_pose,
            v_l_enc,
            v_r_enc,
            wheelbase=config.WHEELBASE_L,
            dt=dt,
        )
        return self.est_pose

    # -----------------------------------------------------------------------
    # R3: Occupancy Grid Mapping from Range Sensor Rays
    # -----------------------------------------------------------------------
    def update_map(
        self,
        rays: Sequence[RayMeasurement],
        step: float = config.SENSOR_RAY_STEP,
    ) -> bool:
        """Project range readings from `self.est_pose` into `self.robot_map`.

        Returns True if any cell state in `self.robot_map` changed.
        """
        self.last_rays = list(rays)

        free_cells: set[tuple[int, int]] = set()
        hit_cells: set[tuple[int, int]] = set()

        est_col, est_row = self._world_to_cell(self.est_pose.x, self.est_pose.y)
        if self._in_bounds(est_col, est_row):
            free_cells.add((est_col, est_row))

        inv_cell = 1.0 / self.cell_size
        cols = self.cols
        rows = self.rows
        walls = self.known_walls.tolist()
        ox = self.est_pose.x
        oy = self.est_pose.y
        base_theta = self.est_pose.theta

        for ray in rays:
            angle = base_theta + ray.rel_angle
            cos_a = math.cos(angle)
            sin_a = math.sin(angle)

            hit_cell: tuple[int, int] | None = None
            if ray.hit:
                hx = ox + ray.distance * cos_a
                hy = oy + ray.distance * sin_a
                if hx >= 0.0 and hy >= 0.0:
                    hc = int(hx * inv_cell)
                    hr = int(hy * inv_cell)
                    if hc < cols and hr < rows:
                        hit_cell = (hc, hr)
                        hit_cells.add(hit_cell)

            # Traverse ray strictly before the endpoint to mark traversed cells FREE
            r = step
            limit = ray.distance
            while r < limit:
                px = ox + r * cos_a
                py = oy + r * sin_a
                if px < 0.0 or py < 0.0:
                    break
                col = int(px * inv_cell)
                row = int(py * inv_cell)
                if col >= cols or row >= rows:
                    break
                if hit_cell is not None and (col, row) == hit_cell:
                    break
                free_cells.add((col, row))
                r += step

        # Remove hit cells from free_cells so a single scan is self-consistent,
        # and NEVER mark the robot's own current estimated cell as occupied.
        hit_cells.discard((est_col, est_row))
        free_cells.difference_update(hit_cells)

        changed = False
        for col, row in free_cells:
            if walls[row][col] == 1:
                continue
            ev = max(-10, int(self._evidence[row, col]) - 1)
            self._evidence[row, col] = ev
            cur = self.robot_map[row, col]
            if (cur == config.CELL_UNKNOWN and ev <= -1) or (cur == config.CELL_OCCUPIED and ev <= -5):
                self.robot_map[row, col] = config.CELL_FREE
                changed = True

        for col, row in hit_cells:
            if walls[row][col] == 1:
                continue
            ev = min(10, int(self._evidence[row, col]) + 1)
            self._evidence[row, col] = ev
            cur = self.robot_map[row, col]
            # Symmetric 1:1 log-odds: real crates hit every tick reach OCCUPIED in 3 ticks (0.06s),
            # while minor sub-cell jitter on already-free corridors is rejected cleanly.
            if (cur == config.CELL_UNKNOWN and ev >= 3) or (cur == config.CELL_FREE and ev >= 5):
                self.robot_map[row, col] = config.CELL_OCCUPIED
                changed = True

        if changed:
            self._map_changed_since_plan = True
        return changed

    def get_map_stats(self) -> dict[str, int]:
        """Return counts of unknown, free, and discovered-obstacle interior cells."""
        non_wall = self.known_walls == 0
        total_interior = int(np.sum(non_wall))
        unknown = int(np.sum(non_wall & (self.robot_map == config.CELL_UNKNOWN)))
        free = int(np.sum(non_wall & (self.robot_map == config.CELL_FREE)))
        discovered_obs = int(np.sum(non_wall & (self.robot_map == config.CELL_OCCUPIED)))
        return {
            "total": total_interior,
            "unknown": unknown,
            "free": free,
            "discovered_obs": discovered_obs,
        }

    # -----------------------------------------------------------------------
    # R4: A* Path Planning & Replanning (reads ONLY `self.robot_map` & `self.est_pose`)
    # -----------------------------------------------------------------------
    def check_replan_reason(self) -> str | None:
        """Return a reason string if replanning is needed, otherwise None."""
        if self.status == "GOAL_REACHED":
            return None

        if self.status == "NO_PATH":
            # Only retry planning if the map changed (e.g. a previously drifted cell cleared)
            return "Map updated (retry)" if self._map_changed_since_plan else None

        if not self.path_cells:
            return "Initial plan"

        # Check if a newly detected obstacle now blocks the UPCOMING planned path
        # (never block on index 0 / already-passed cells behind the robot!)
        check_from = self.waypoint_idx if self.waypoint_idx > 0 else (1 if len(self.path_cells) > 1 else 0)
        if path_is_blocked(self.robot_map, self.path_cells, start_idx=check_from):
            return "Obstacle blocked path"

        # Check if the robot deviated significantly from the active waypoint (e.g. after manual move)
        if self.waypoint_idx < len(self.path_world):
            wx, wy = self.path_world[self.waypoint_idx]
            if math.hypot(wx - self.est_pose.x, wy - self.est_pose.y) > config.OFF_PATH_REPLAN_DIST:
                return "Off-path recovery"

        return None

    def plan_path(self, reason: str = "Replan") -> bool:
        """Run A* on `self.robot_map` from `self.est_pose` to `self.goal_cell`.

        Returns True if a path was found, False if no path exists.
        """
        start_cell = self._world_to_cell(self.est_pose.x, self.est_pose.y)
        self._map_changed_since_plan = False
        self.replan_count += 1

        cells = astar_plan(self.robot_map, start_cell, self.goal_cell)
        if cells is None:
            self.path_cells = []
            self.path_world = []
            self.waypoint_idx = 0
            self.status = "NO_PATH"
            self.last_replan_reason = "No path exists!"
            return False

        self.path_cells = cells
        self.path_world = [self._cell_to_world(c, r) for c, r in cells]
        # Skip index 0 only if we are already close to its center; otherwise finish
        # centering in cells[0] first so a mid-turn replan never clips a wall corner.
        if len(cells) > 1:
            c0x, c0y = self.path_world[0]
            if math.hypot(c0x - self.est_pose.x, c0y - self.est_pose.y) <= 0.14:
                self.waypoint_idx = 1
            else:
                self.waypoint_idx = 0
        else:
            self.waypoint_idx = 0
        self.status = "NAVIGATING"
        self.last_replan_reason = reason
        return True

    def get_remaining_path_length(self) -> float:
        """Remaining distance along planned waypoints in metres (including current leg)."""
        if not self.path_world or self.waypoint_idx >= len(self.path_world):
            return 0.0
        wx, wy = self.path_world[self.waypoint_idx]
        first_leg = math.hypot(wx - self.est_pose.x, wy - self.est_pose.y)
        return first_leg + path_length_metres(self.path_world, start_idx=self.waypoint_idx)

    # -----------------------------------------------------------------------
    # R1 / R2 / R4: Wheel Control (strictly based on `self.est_pose`)
    # -----------------------------------------------------------------------
    def compute_wheel_commands(
        self,
        auto_mode: bool = True,
        target_xy: tuple[float, float] | None = None,
        manual_cmd: tuple[float, float] | None = None,
    ) -> tuple[float, float, bool]:
        """Compute desired wheel speeds (vL, vR) using ONLY `self.est_pose`.

        Returns:
            (v_l, v_r, custom_target_reached)
        """
        # 1. Manual keyboard override
        if manual_cmd is not None:
            v_des, omega_des = manual_cmd
            v_l, v_r = inverse_kinematics(v_des, omega_des)
            return v_l, v_r, False

        # 2. Custom clicked target override
        if target_xy is not None:
            return go_to_point_controller(self.est_pose, target_xy, slow_down=True)

        # 3. Autonomous A* path-following mode (R4)
        if not auto_mode or self.status in ("GOAL_REACHED", "NO_PATH"):
            return 0.0, 0.0, False

        if not self.path_world:
            return 0.0, 0.0, False

        # Advance past intermediate waypoints once within WAYPOINT_TOLERANCE
        while self.waypoint_idx < len(self.path_world) - 1:
            wx, wy = self.path_world[self.waypoint_idx]
            if math.hypot(wx - self.est_pose.x, wy - self.est_pose.y) <= config.WAYPOINT_TOLERANCE:
                self.waypoint_idx += 1
            else:
                break

        is_final = self.waypoint_idx >= len(self.path_world) - 1
        active_wp = self.path_world[self.waypoint_idx]

        # Check arrival at Goal G (based on est_pose!)
        if is_final:
            dist_goal = math.hypot(active_wp[0] - self.est_pose.x, active_wp[1] - self.est_pose.y)
            if dist_goal <= config.GOAL_TOLERANCE:
                self.status = "GOAL_REACHED"
                self.last_replan_reason = "Goal reached (est.)"
                return 0.0, 0.0, False

        v_l, v_r, _ = go_to_point_controller(
            self.est_pose,
            active_wp,
            goal_tolerance=config.GOAL_TOLERANCE if is_final else config.WAYPOINT_TOLERANCE,
            slow_down=is_final,
        )
        return v_l, v_r, False
