"""True World representation: walls, seed-based obstacles, ray-casting, encoders & physics.

IMPORTANT SEPARATION RULE:
- TrueWorld owns `wall_grid` (known to the robot) and `true_grid` (walls + hidden obstacles).
- The Robot ONLY receives `get_known_walls()` at startup and sensor measurements (`cast_rays`,
  `read_encoders`) each tick. It NEVER accesses `true_grid` or `true_pose`.
"""

from __future__ import annotations

from dataclasses import dataclass
import math
import random

import numpy as np

import config
from kinematics import Pose, forward_kinematics


@dataclass(frozen=True)
class RayReading:
    """Single egocentric range sensor measurement returned by TrueWorld.

    Notice it contains ONLY sensor-frame data (relative angle, distance in metres,
    whether an obstacle/wall was hit) — NO ground-truth world coordinates or map!
    """

    rel_angle: float  # Angle relative to robot heading (radians)
    distance: float   # Measured distance along ray (metres), <= SENSOR_MAX_RANGE
    hit: bool         # True if the ray struck a wall or obstacle within max range


# ---------------------------------------------------------------------------
# Grid <-> World coordinate helpers (metres <-> integer cell indices)
# Grid storage convention: grid[row, col] with shape (GRID_ROWS, GRID_COLS).
# ---------------------------------------------------------------------------
def world_to_cell(x: float, y: float, cell_size: float = config.CELL_SIZE) -> tuple[int, int]:
    """Convert physical coordinates (x, y) in metres to grid cell (col, row)."""
    col = int(math.floor(x / cell_size))
    row = int(math.floor(y / cell_size))
    return col, row


def cell_to_world(col: int, row: int, cell_size: float = config.CELL_SIZE) -> tuple[float, float]:
    """Convert grid cell (col, row) to the cell center (x, y) in metres."""
    x = (col + 0.5) * cell_size
    y = (row + 0.5) * cell_size
    return x, y


def in_bounds(col: int, row: int, cols: int = config.GRID_COLS, rows: int = config.GRID_ROWS) -> bool:
    """Return True if (col, row) lies inside the grid."""
    return 0 <= col < cols and 0 <= row < rows


class TrueWorld:
    """Ground-truth 2D grid world used ONLY for physics, collision, encoders, and ray-casting."""

    def __init__(
        self,
        seed: int = config.DEFAULT_SEED,
        num_obstacles: int = config.NUM_OBSTACLES,
    ) -> None:
        self.seed = seed
        self.num_obstacles = num_obstacles
        self.cols = config.GRID_COLS
        self.rows = config.GRID_ROWS
        self.cell_size = config.CELL_SIZE
        self.width = config.WORLD_W
        self.height = config.WORLD_H

        self.start_cell = config.START_CELL
        self.goal_cell = config.GOAL_CELL
        self.start_xy = cell_to_world(*self.start_cell, self.cell_size)
        self.goal_xy = cell_to_world(*self.goal_cell, self.cell_size)

        # Layer 1: Known building walls (fixed across all seeds)
        self.wall_grid = self._build_walls()

        # Layer 2: Hidden random obstacles (generated deterministically from `seed`)
        self.obstacle_grid = self._generate_obstacles(seed, num_obstacles)

        # Ground-truth occupied grid = walls OR obstacles
        self.true_grid = np.bitwise_or(self.wall_grid, self.obstacle_grid)

        # Dedicated RNG for simulated wheel encoder noise (kept separate from obstacle RNG
        # so changing noise never alters the building obstacles for a given seed!)
        self._encoder_rng = random.Random(seed + 100_003)

    def _build_walls(self) -> np.ndarray:
        """Create a simple building floorplan with rooms and wide doorways."""
        walls = np.zeros((self.rows, self.cols), dtype=np.uint8)

        # Outer boundary walls
        walls[0, :] = 1
        walls[self.rows - 1, :] = 1
        walls[:, 0] = 1
        walls[:, self.cols - 1] = 1

        # Interior vertical wall 1 (col = 6) with two doorways: rows 4-5 and 12-14
        for r in range(1, self.rows - 1):
            if r not in (4, 5, 12, 13, 14):
                walls[r, 6] = 1

        # Interior vertical wall 2 (col = 13) with two doorways: rows 1-3 and 9-10
        for r in range(1, self.rows - 1):
            if r not in (1, 2, 3, 9, 10):
                walls[r, 13] = 1

        # Interior horizontal divider (row = 7) between col 6 and col 13, doorway at cols 9-10
        for c in range(7, 13):
            if c not in (9, 10):
                walls[7, c] = 1

        return walls

    def _generate_obstacles(self, seed: int, num_obstacles: int) -> np.ndarray:
        """Place random obstacle cells deterministically using a local RNG."""
        obstacles = np.zeros((self.rows, self.cols), dtype=np.uint8)
        rng = random.Random(seed)

        # Keep a 3x3 clearance zone around Start S and Goal G so the robot is never
        # spawned on top of an obstacle.
        protected: set[tuple[int, int]] = set()
        for cx, cy in (self.start_cell, self.goal_cell):
            for dc in (-1, 0, 1):
                for dr in (-1, 0, 1):
                    protected.add((cx + dc, cy + dr))

        candidates: list[tuple[int, int]] = []
        for r in range(1, self.rows - 1):
            for c in range(1, self.cols - 1):
                if self.wall_grid[r, c] == 0 and (c, r) not in protected:
                    candidates.append((c, r))

        count = min(num_obstacles, len(candidates))
        chosen = rng.sample(candidates, count)
        for c, r in chosen:
            obstacles[r, c] = 1

        return obstacles

    def get_known_walls(self) -> np.ndarray:
        """Return a safe copy of ONLY the known walls (for initializing the robot's map)."""
        return self.wall_grid.copy()

    def get_start_pose(self) -> Pose:
        """Return the robot's initial true pose at Start S."""
        return Pose(self.start_xy[0], self.start_xy[1], config.START_THETA)

    def collides(self, x: float, y: float, radius: float = config.ROBOT_RADIUS) -> bool:
        """Check whether a circle at (x, y) with given radius overlaps any wall or obstacle."""
        if x - radius < 0.0 or x + radius > self.width:
            return True
        if y - radius < 0.0 or y + radius > self.height:
            return True

        center_col, center_row = world_to_cell(x, y, self.cell_size)
        r_sq = radius * radius

        # Only need to check the 3x3 grid neighborhood around the robot center
        for row in range(center_row - 1, center_row + 2):
            for col in range(center_col - 1, center_col + 2):
                is_blocked = (
                    not in_bounds(col, row, self.cols, self.rows)
                    or self.true_grid[row, col] == 1
                )
                if not is_blocked:
                    continue

                # Closest point on this square cell to the circle center (x, y)
                x_min = col * self.cell_size
                x_max = (col + 1) * self.cell_size
                y_min = row * self.cell_size
                y_max = (row + 1) * self.cell_size

                closest_x = max(x_min, min(x, x_max))
                closest_y = max(y_min, min(y, y_max))

                dx = x - closest_x
                dy = y - closest_y
                if dx * dx + dy * dy < r_sq:
                    return True

        return False

    def reset_encoder_rng(self) -> None:
        """Reset the encoder noise RNG deterministically for reproducible reruns."""
        self._encoder_rng = random.Random(self.seed + 100_003)

    def cast_rays(
        self,
        true_pose: Pose,
        num_rays: int = config.SENSOR_NUM_RAYS,
        max_range: float = config.SENSOR_MAX_RANGE,
        step: float = config.SENSOR_RAY_STEP,
    ) -> list[RayReading]:
        """R3: Cast range-sensor rays from `true_pose` against `self.true_grid`.

        Walks each ray forward in small metre increments (`step`) until hitting
        an occupied cell (wall or hidden obstacle) or reaching `max_range`.
        Returns pure egocentric `(rel_angle, distance, hit)` readings.
        """
        if step <= 0 or max_range <= 0 or num_rays <= 0:
            raise ValueError("Ray count, range and step must be positive")
        step = min(step, self.cell_size)
        readings: list[RayReading] = []
        inv_cell = 1.0 / self.cell_size
        cols = self.cols
        rows = self.rows
        grid = self.true_grid.tolist()
        ox = true_pose.x
        oy = true_pose.y
        base_theta = true_pose.theta
        angle_step = (2.0 * math.pi) / num_rays

        for i in range(num_rays):
            rel_angle = angle_step * i
            world_angle = base_theta + rel_angle
            cos_a = math.cos(world_angle)
            sin_a = math.sin(world_angle)

            hit = False
            hit_dist = max_range
            # Always include the last partial step (e.g. 2.48 -> 2.50 m).
            previous_col = math.floor(ox * inv_cell)
            previous_row = math.floor(oy * inv_cell)
            dist_now = 0.0
            while dist_now < max_range:
                dist_now = min(dist_now + step, max_range)
                px = ox + dist_now * cos_a
                py = oy + dist_now * sin_a
                col, row = math.floor(px * inv_cell), math.floor(py * inv_cell)
                if col == previous_col and row == previous_row:
                    continue
                # Locate the crossing(s) between two samples. A short step
                # can cross BOTH a vertical and a horizontal grid line.
                tx = ty = -math.inf
                if col != previous_col:
                    tx = (max(col, previous_col) * self.cell_size - ox) / cos_a
                if row != previous_row:
                    ty = (max(row, previous_row) * self.cell_size - oy) / sin_a
                if col != previous_col and row != previous_row and tx != ty:
                    # Check the sliver of the side cell before the diagonal cell.
                    side_x, side_y = (col, previous_row) if tx < ty else (previous_col, row)
                    if not (0 <= side_x < cols and 0 <= side_y < rows) or grid[side_y][side_x]:
                        hit = True
                        hit_dist = max(0.0, min(tx, ty))
                        break
                if not (0 <= col < cols and 0 <= row < rows) or grid[row][col]:
                    hit = True
                    hit_dist = max(0.0, min(dist_now, max(tx, ty)))
                    break
                previous_col, previous_row = col, row

            readings.append(RayReading(rel_angle=rel_angle, distance=hit_dist, hit=hit))

        return readings

    def read_encoders(
        self,
        v_l_true: float,
        v_r_true: float,
        noise_alpha: float = config.ENCODER_NOISE_DEFAULT,
    ) -> tuple[float, float]:
        """Simulate noisy wheel encoder readings from true wheel linear speeds (R2).

        Noise model:
            sigma_L = noise_alpha * |v_l_true|
            sigma_R = noise_alpha * |v_r_true|
            v_l_enc = v_l_true + N(0, sigma_L^2)
            v_r_enc = v_r_true * (1 + bias_r) + N(0, sigma_R^2)

        Because sigma scales with |v_wheel|, a stationary robot does not drift.
        When noise_alpha == 0, encoders are ideal (zero drift).
        """
        if noise_alpha <= 0.0:
            return v_l_true, v_r_true

        sigma_l = noise_alpha * abs(v_l_true)
        sigma_r = noise_alpha * abs(v_r_true)
        bias_r = config.ENCODER_BIAS_RATIO * noise_alpha

        v_l_enc = v_l_true + (self._encoder_rng.gauss(0.0, sigma_l) if sigma_l > 0.0 else 0.0)
        v_r_enc = v_r_true * (1.0 + bias_r) + (
            self._encoder_rng.gauss(0.0, sigma_r) if sigma_r > 0.0 else 0.0
        )
        return v_l_enc, v_r_enc

    def step(
        self,
        true_pose: Pose,
        v_l: float,
        v_r: float,
        dt: float = config.DT,
    ) -> tuple[Pose, float, float, bool]:
        """Advance the true robot pose by one tick using forward kinematics + collision check.

        Returns:
            (next_pose, v_l_applied, v_r_applied, collided):
            - next_pose: updated ground-truth pose
            - v_l_applied, v_r_applied: clamped wheel speeds actually spun by the motors
              (when colliding, motors still spin/slip against the obstacle -> encoder drift!)
            - collided: whether a collision blocked translation
        """
        v_l_clamped = max(-config.V_MAX, min(config.V_MAX, v_l))
        v_r_clamped = max(-config.V_MAX, min(config.V_MAX, v_r))

        candidate = forward_kinematics(
            true_pose, v_l_clamped, v_r_clamped, wheelbase=config.WHEELBASE_L, dt=dt
        )

        if self.collides(candidate.x, candidate.y, config.ROBOT_RADIUS):
            # Block translation into the obstacle, but allow rotation in place so
            # the robot can turn away from the wall.
            return Pose(true_pose.x, true_pose.y, candidate.theta), v_l_clamped, v_r_clamped, True

        return candidate, v_l_clamped, v_r_clamped, False
