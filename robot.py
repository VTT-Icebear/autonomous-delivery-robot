"""Robot agent (R2 Odometry, R3 Occupancy Grid Mapping, R4 A* Path Planning & Replanning).

STRICT SEPARATION RULE:
- Notice this module does NOT import `world.py` and NEVER receives `TrueWorld` or `true_pose`.
- At initialization, the robot receives ONLY `start_pose`, `goal_cell`, and a copy of `known_walls`.
- Every tick, it updates its belief from sensor data, plans on `robot_map`,
  and drives from `est_pose`. The EKF knows the configured encoder noise level.
"""

from __future__ import annotations

import math
from typing import NamedTuple, Protocol, Sequence

import numpy as np

import config
import ekf
from grid import ray_cells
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


class SurfaceHit(NamedTuple):
    cell: tuple[int, int]
    axis: str       # x for a vertical face, y for a horizontal face
    line: float     # coordinate of the grid line in metres
    along: float    # coordinate parallel to the face


class Robot:
    """Autonomous delivery robot maintaining odometry (R2), map (R3), and A* planner (R4)."""

    def __init__(
        self,
        start_pose: Pose,
        goal_cell: tuple[int, int],
        known_walls: np.ndarray,
        wall_correction: bool = True,
    ) -> None:
        self.wall_correction = wall_correction
        self.rows, self.cols = known_walls.shape
        self.cell_size = config.CELL_SIZE
        self.goal_cell: tuple[int, int] = goal_cell
        self.goal_xy: tuple[float, float] = self._cell_to_world(*goal_cell)

        # Known building walls (prior knowledge given by the assignment)
        self.known_walls: np.ndarray = known_walls.astype(np.uint8).copy()

        # R2: Wheel odometry predicts the pose. Optional wall readings refine it.
        self.est_pose: Pose = Pose(start_pose.x, start_pose.y, start_pose.theta)
        self.pose_cov = np.zeros((3, 3))  # start pose is given exactly
        self.last_wall_count = 0
        self.last_v_l_enc: float = 0.0
        self.last_v_r_enc: float = 0.0

        # R3: 3-state occupancy grid (CELL_UNKNOWN = -1, CELL_FREE = 0, CELL_OCCUPIED = 1)
        # Plus a lightweight symmetric evidence counter [-10, +10] per cell so brief
        # grazing rays don't cause single-tick flickering while still marking real obstacles quickly.
        self.robot_map: np.ndarray = self._init_occupancy_grid()
        self._evidence: np.ndarray = np.zeros((self.rows, self.cols), dtype=np.int8)
        self.last_rays: list[RayMeasurement] = []
        self.last_scan_stop = False
        self._map_changed_since_plan: bool = True

        # R4: A* Path Planning & Replanning state
        self.path_cells: list[tuple[int, int]] = []
        self.path_world: list[tuple[float, float]] = []
        self.waypoint_idx: int = 0
        self._skipped_start = False
        self.replan_count: int = 0
        self.last_replan_reason: str = "Waiting to plan"
        self.status = "NAVIGATING"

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

    def _stop_planning(self, status: str, reason: str) -> None:
        self.path_cells = []
        self.path_world = []
        self.waypoint_idx = 0
        self._skipped_start = False
        self.status = status
        self.last_replan_reason = reason

    def _check_estimate(self) -> bool:
        """Reject impossible origins without guessing where the robot really is."""
        col, row = self._world_to_cell(self.est_pose.x, self.est_pose.y)
        if not self._in_bounds(col, row) or self.known_walls[row, col]:
            self._stop_planning("POSE_INVALID", "Estimate in wall or off map")
            return False
        if self.status == "POSE_INVALID":
            # Manual motion or a new wall observation restored a valid origin.
            self.status = "NAVIGATING"
        return True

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
        self.pose_cov.fill(0)
        self.last_wall_count = 0
        self.last_v_l_enc = 0.0
        self.last_v_r_enc = 0.0
        self.robot_map = self._init_occupancy_grid()
        self._evidence = np.zeros((self.rows, self.cols), dtype=np.int8)
        self.last_rays = []
        self.last_scan_stop = False
        self._map_changed_since_plan = True

        self.path_cells = []
        self.path_world = []
        self.waypoint_idx = 0
        self._skipped_start = False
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
        *,
        noise_alpha: float = config.ENCODER_NOISE_DEFAULT,
    ) -> Pose:
        """Predict from measured wheel speeds. Only the EKF needs covariance."""
        if self.wall_correction:
            self.pose_cov = ekf.predict_covariance(
                self.pose_cov, self.est_pose.theta, v_l_enc * dt, v_r_enc * dt, noise_alpha
            )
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
    def _surface_hit(self, ray: RayMeasurement,
                     margin: float = config.FACE_MARGIN) -> SurfaceHit | None:
        """Estimate which cell face a hit enters, using only range and estimated pose.

        Ignore glancing hits, where a small bearing error changes the target cell.
        A corner or a point far from both grid lines gives no reliable face.
        """
        angle = self.est_pose.theta + ray.rel_angle
        dx, dy = math.cos(angle), math.sin(angle)
        x = self.est_pose.x + ray.distance * dx
        y = self.est_pose.y + ray.distance * dy
        size = self.cell_size
        i, j = round(x / size), round(y / size)
        ex, ey = i * size - x, j * size - y
        if abs(ex) <= margin < abs(ey) and abs(dx) > 0.15:
            cell = (i if dx > 0 else i - 1, math.floor(y / size))
            return SurfaceHit(cell, 'x', i * size, y)
        if abs(ey) <= margin < abs(ex) and abs(dy) > 0.15:
            cell = (math.floor(x / size), j if dy > 0 else j - 1)
            return SurfaceHit(cell, 'y', j * size, x)
        return None

    def _first_visible_hit(self, ray: RayMeasurement, distance: float,
                           target: tuple[int, int]) -> bool:
        """Reject a landmark behind a nearer wall or a previously mapped crate."""
        pose = self.est_pose
        angle = pose.theta + ray.rel_angle
        for col, row, _, _ in ray_cells(
            pose.x, pose.y, math.cos(angle), math.sin(angle),
            distance, self.cell_size / 2, self.cell_size
        ):
            if not self._in_bounds(col, row):
                return False
            if self.robot_map[row, col] == config.CELL_OCCUPIED:
                return (col, row) == target
        return False

    def _correct_from_walls(self, rays: Sequence[RayMeasurement]) -> None:
        """Match visible wall faces, then correct x, y and heading together."""
        groups: dict[tuple[str, float], list[tuple[float, ekf.WallReading]]] = {}
        for ray in rays:
            if not ray.hit:
                continue
            face = self._surface_hit(ray, config.WALL_MATCH_MARGIN)
            if face is None:
                continue
            col, row = face.cell
            if not self._in_bounds(col, row) or not self.known_walls[row, col]:
                continue
            h, jacobian = ekf.wall_range(self.est_pose, ray.rel_angle, face.axis, face.line)
            if h <= 0 or abs(ray.distance - h) > config.WALL_MATCH_MARGIN:
                continue
            if not self._first_visible_hit(ray, h, face.cell):
                continue
            reading = ekf.WallReading(ray.distance - h, jacobian)
            groups.setdefault((face.axis, face.line), []).append((face.along, reading))

        # Keep at most two separated observations of each wall line. This
        # limits repeated evidence while retaining information about heading.
        selected = []
        for points in groups.values():
            low, high = min(points), max(points)
            if high[0] - low[0] >= self.cell_size / 2:
                selected.extend((low[1], high[1]))
            else:
                # Prefer the ray closest to perpendicular to this wall.
                selected.append(min(points, key=lambda p: abs(p[1].jacobian[2]))[1])
        self.last_wall_count = len(selected)
        self.est_pose, self.pose_cov = ekf.correct(self.est_pose, self.pose_cov, selected)

    def _mapping_hit(self, rays: Sequence[RayMeasurement], index: int,
                     dx: float, dy: float) -> tuple[int, int] | None:
        """Use two nearby hits to distinguish a flat face from a corner.

        A drifted row of hits can still agree on the orientation of a face.
        This is only evidence for the map. It never corrects the pose.
        """
        ray = rays[index]
        if not ray.hit:
            return None
        x = self.est_pose.x + ray.distance * dx
        y = self.est_pose.y + ray.distance * dy
        size = self.cell_size
        margin = config.FACE_MARGIN
        for other in (rays[index - 1], rays[(index + 1) % len(rays)]):
            if not other.hit or other is ray:
                continue
            angle = self.est_pose.theta + other.rel_angle
            nx, ny = math.cos(angle), math.sin(angle)
            x2 = self.est_pose.x + other.distance * nx
            y2 = self.est_pose.y + other.distance * ny
            span_x, span_y = abs(x - x2), abs(y - y2)
            # A vertical face has similar x values and a clear span in y.
            # Both beams must approach from the same side of the face.
            if span_x <= margin and 2 * margin < span_y < size and abs(dx) > 0.5 and dx * nx > 0:
                row = math.floor(y / size)
                if row != math.floor(y2 / size):
                    return None
                line = round((x + x2) / (2 * size))
                return (line if dx > 0 else line - 1, row)
            if span_y <= margin and 2 * margin < span_x < size and abs(dy) > 0.5 and dy * ny > 0:
                col = math.floor(x / size)
                if col != math.floor(x2 / size):
                    return None
                line = round((y + y2) / (2 * size))
                return (col, line if dy > 0 else line - 1)

        # A single reading still needs a close, unambiguous grid face.
        face = self._surface_hit(ray)
        return face.cell if face else None

    def update_map(
        self,
        rays: Sequence[RayMeasurement],
        step: float = config.SENSOR_RAY_STEP,
    ) -> bool:
        """Project range readings from `self.est_pose` into `self.robot_map`.

        Returns True if any cell state in `self.robot_map` changed.
        """
        if step <= 0:
            raise ValueError("Ray step must be positive")
        # Repeated identical scans at rest carry no new information in this
        # simulator. Mapping can still accumulate its usual per-scan evidence.
        stationary = self.last_v_l_enc == self.last_v_r_enc == 0.0
        scan = list(rays)
        repeated = stationary and self.last_rays == scan
        self.last_rays = scan
        if self.wall_correction and not repeated:
            self._correct_from_walls(rays)
        elif not self.wall_correction:
            self.last_wall_count = 0
        if not self._check_estimate():
            return False  # Do not map a scan projected from inside a known wall.

        ox, oy = self.est_pose.x, self.est_pose.y
        est_col, est_row = self._world_to_cell(ox, oy)
        free_cells = {(est_col, est_row)}
        hit_cells: set[tuple[int, int]] = set()
        walls = self.known_walls.tolist()
        size = self.cell_size
        margin = config.FACE_MARGIN

        for index, ray in enumerate(rays):
            angle = self.est_pose.theta + ray.rel_angle
            dx, dy = math.cos(angle), math.sin(angle)
            hit_cell = self._mapping_hit(rays, index, dx, dy)
            uncertain_cell = None
            if ray.hit and hit_cell is None:
                # The final cell of an unresolved hit is not evidence of free space.
                uncertain_cell = self._world_to_cell(ox + ray.distance * dx, oy + ray.distance * dy)

            for col, row, entry, exit_ in ray_cells(ox, oy, dx, dy, ray.distance, step, size):
                if not self._in_bounds(col, row) or walls[row][col] or (col, row) == uncertain_cell:
                    break
                if (col, row) == hit_cell:
                    hit_cells.add(hit_cell)
                    break

                # A ray barely clipping a corner is weak evidence. Require the
                # midpoint of its segment inside this cell to clear every edge.
                middle = (entry + exit_) / 2
                fx = ox + middle * dx - col * size
                fy = oy + middle * dy - row * size
                if margin < fx < size - margin and margin < fy < size - margin:
                    free_cells.add((col, row))
            else:
                # The measured range can end just short of the inferred face.
                if hit_cell is not None and self._in_bounds(*hit_cell):
                    hit_cells.add(hit_cell)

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
            # Unknown cells need three net hits. Previously free cells need stronger evidence.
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
        if self.status in ("GOAL_REACHED", "POSE_INVALID"):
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

        # A sharp turn can leave us too close to a corner on the first leg.
        # Replan from the same cell once, this time visiting its centre.
        if self.last_scan_stop and self._skipped_start and self.waypoint_idx == 1:
            x, y = self.est_pose.x, self.est_pose.y
            if (self._world_to_cell(x, y) == self.path_cells[0]
                    and math.dist((x, y), self.path_world[0]) > config.REPLAN_CENTER_RADIUS):
                return "Recenter after scan stop"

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
        if not self._check_estimate():
            return False
        start_cell = self._world_to_cell(self.est_pose.x, self.est_pose.y)
        self._map_changed_since_plan = False
        self.replan_count += 1

        cells = astar_plan(self.robot_map, start_cell, self.goal_cell)
        if cells is None:
            self._stop_planning("NO_PATH", "No route on current map")
            return False

        self.path_cells = cells
        self.path_world = [self._cell_to_world(c, r) for c, r in cells]
        start = self.est_pose.x, self.est_pose.y
        self._skipped_start = (len(cells) > 1 and
                               math.dist(start, self.path_world[0]) <= config.REPLAN_CENTER_RADIUS)
        self.waypoint_idx = 1 if self._skipped_start else 0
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
    # R1–R4: Follow the planned path using the estimate and the latest scan
    # -----------------------------------------------------------------------
    def _avoid_contact(self, left: float, right: float) -> tuple[float, float]:
        """Steer away from close surfaces, then check one step in the robot frame."""
        speed = (left + right) / 2
        if speed <= 0:
            return left, right  # A circular robot can turn in place.

        # Lateral component of the repulsive field (Path Planning, slide 28).
        # A hit on the left has positive sin(angle) and requests a right turn.
        lateral = 0.0
        clearance = config.ROBOT_RADIUS + config.STOP_CLEARANCE
        for ray in self.last_rays:
            if ray.hit and ray.distance < config.REPULSION_RANGE:
                d = max(ray.distance, config.ROBOT_RADIUS)
                lateral -= math.sin(ray.rel_angle) * (1 / d - 1 / config.REPULSION_RANGE) / d**2
                # Inside the buffer, allow a step that increases the closest
                # distance even if one oblique return gets slightly nearer.
                clearance = min(clearance, d)
        if lateral:
            limit = config.OMEGA_MAX
            turn = max(-limit, min(limit, config.REPULSION_GAIN * lateral))
            omega = (right - left) / config.WHEELBASE_L
            left, right = inverse_kinematics(speed, max(-limit, min(limit, omega + turn)))

        # The scan is relative to the robot, so this check does not depend on
        # the global pose estimate. Allow motion away from a nearby obstacle.
        move = forward_kinematics(Pose(0, 0, 0), left, right)
        reach = clearance + math.hypot(move.x, move.y)
        for ray in self.last_rays:
            if not ray.hit or ray.distance >= reach:
                continue
            x = ray.distance * math.cos(ray.rel_angle)
            y = ray.distance * math.sin(ray.rel_angle)
            if math.hypot(x - move.x, y - move.y) < clearance:
                self.status = "SCAN_STOP"
                self.last_scan_stop = True
                return 0.0, 0.0
        return left, right

    def compute_wheel_commands(
        self,
        auto_mode: bool = True,
        target_xy: tuple[float, float] | None = None,
        manual_cmd: tuple[float, float] | None = None,
    ) -> tuple[float, float, bool]:
        """Compute wheel speeds from the estimated pose, plan and local scan.

        Returns:
            (v_l, v_r, custom_target_reached)
        """
        # A scan stop applies to one command. Keep observing and retry the
        # current path unless new evidence has caused A* to replace it.
        self.last_scan_stop = False
        if self.status == "SCAN_STOP":
            self.status = "NAVIGATING"

        # 1. Manual keyboard override
        if manual_cmd is not None:
            v_des, omega_des = manual_cmd
            v_l, v_r = inverse_kinematics(v_des, omega_des)
            return v_l, v_r, False

        # Keyboard motion is still available for manual recovery.
        if self.status == "POSE_INVALID":
            return 0.0, 0.0, False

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
            if dist_goal <= config.STOP_RADIUS:
                self.status = "GOAL_REACHED"
                self.last_replan_reason = "Goal reached (est.)"
                return 0.0, 0.0, False

        v_l, v_r, _ = go_to_point_controller(
            self.est_pose,
            active_wp,
            goal_tolerance=config.STOP_RADIUS if is_final else config.WAYPOINT_TOLERANCE,
            slow_down=is_final,
        )
        v_l, v_r = self._avoid_contact(v_l, v_r)
        return v_l, v_r, False
