"""R4: Self-written A* grid path planner operating ONLY on the robot's occupancy map.

STRICT SEPARATION RULE:
- This module reads ONLY `robot_map` (CELL_UNKNOWN, CELL_FREE, CELL_OCCUPIED).
- It has zero knowledge of `TrueWorld` or hidden obstacles.

Key design properties (for demo explanation):
- Optimistic assumption: both FREE (0) and UNKNOWN (-1) cells are traversable;
  only OCCUPIED (1) cells are blocked.
- 8-connected grid motion (cardinal cost = 1, diagonal cost = sqrt(2)) with strict
  no-corner-cutting: a diagonal step is allowed ONLY if both adjacent cardinal cells
  are non-occupied, keeping safe physical clearance for the circular robot.
- Octile distance heuristic h(n) = max(dx, dy) + (sqrt(2) - 1) * min(dx, dy):
  admissible and consistent on an 8-connected grid, guaranteeing a shortest path
  on the robot's current map.
"""

from __future__ import annotations

import heapq
import math

import numpy as np

import config

SQRT2 = math.sqrt(2.0)

# 8 neighbor offsets: (dc, dr, step_cost)
_NEIGHBORS: tuple[tuple[int, int, float], ...] = (
    (1, 0, 1.0),
    (-1, 0, 1.0),
    (0, 1, 1.0),
    (0, -1, 1.0),
    (1, 1, SQRT2),
    (1, -1, SQRT2),
    (-1, 1, SQRT2),
    (-1, -1, SQRT2),
)


def octile_heuristic(a: tuple[int, int], b: tuple[int, int]) -> float:
    """Admissible & consistent heuristic for 8-connected grids."""
    dx = abs(a[0] - b[0])
    dy = abs(a[1] - b[1])
    return max(dx, dy) + (SQRT2 - 1.0) * min(dx, dy)


def astar_plan(
    robot_map: np.ndarray,
    start_cell: tuple[int, int],
    goal_cell: tuple[int, int],
) -> list[tuple[int, int]] | None:
    """Find a shortest path from `start_cell` to `goal_cell` on `robot_map`.

    Args:
        robot_map : 2D int8 array indexed as robot_map[row, col].
        start_cell: (col, row) of the robot's estimated position.
        goal_cell : (col, row) of Goal G.

    Returns:
        Ordered list of (col, row) cells from start_cell to goal_cell inclusive,
        or None if no path exists.
    """
    rows, cols = robot_map.shape
    sc, sr = start_cell
    gc, gr = goal_cell

    if not (0 <= sc < cols and 0 <= sr < rows):
        return None
    if not (0 <= gc < cols and 0 <= gr < rows):
        return None
    if robot_map[sr, sc] == config.CELL_OCCUPIED or robot_map[gr, gc] == config.CELL_OCCUPIED:
        return None
    if start_cell == goal_cell:
        return [start_cell]

    # Priority queue entries: (f_score, tie_breaker, cell)
    open_heap: list[tuple[float, int, tuple[int, int]]] = []
    counter = 0
    heapq.heappush(open_heap, (octile_heuristic(start_cell, goal_cell), counter, start_cell))

    came_from: dict[tuple[int, int], tuple[int, int]] = {}
    g_score: dict[tuple[int, int], float] = {start_cell: 0.0}
    closed: set[tuple[int, int]] = set()

    while open_heap:
        _, _, current = heapq.heappop(open_heap)
        if current in closed:
            continue
        if current == goal_cell:
            return _reconstruct_path(came_from, current)

        closed.add(current)
        cc, cr = current
        cur_g = g_score[current]

        for dc, dr, move_cost in _NEIGHBORS:
            nc, nr = cc + dc, cr + dr
            if not (0 <= nc < cols and 0 <= nr < rows):
                continue
            if robot_map[nr, nc] == config.CELL_OCCUPIED:
                continue

            # Prevent cutting corners around occupied walls or obstacles on diagonal steps
            if dc != 0 and dr != 0:
                if (
                    robot_map[cr, nc] == config.CELL_OCCUPIED
                    or robot_map[nr, cc] == config.CELL_OCCUPIED
                ):
                    continue

            neighbor = (nc, nr)
            if neighbor in closed:
                continue

            tentative_g = cur_g + move_cost
            if tentative_g < g_score.get(neighbor, float("inf")):
                came_from[neighbor] = current
                g_score[neighbor] = tentative_g
                f_val = tentative_g + octile_heuristic(neighbor, goal_cell)
                counter += 1
                heapq.heappush(open_heap, (f_val, counter, neighbor))

    return None


def path_is_blocked(
    robot_map: np.ndarray,
    path_cells: list[tuple[int, int]],
    start_idx: int = 0,
) -> bool:
    """Return True if any remaining cell or diagonal transition on `path_cells` is OCCUPIED."""
    if not path_cells or start_idx >= len(path_cells):
        return False

    rows, cols = robot_map.shape
    for i in range(start_idx, len(path_cells)):
        c, r = path_cells[i]
        if not (0 <= c < cols and 0 <= r < rows) or robot_map[r, c] == config.CELL_OCCUPIED:
            return True
        # The edge INTO the current target is still being driven. Only
        # inspect its two side cells, not the cell already left behind.
        if i > 0:
            pc, pr = path_cells[i - 1]
            dc, dr = c - pc, r - pr
            if abs(dc) == 1 and abs(dr) == 1:
                if (
                    robot_map[pr, c] == config.CELL_OCCUPIED
                    or robot_map[r, pc] == config.CELL_OCCUPIED
                ):
                    return True
    return False


def path_length_metres(path_world: list[tuple[float, float]], start_idx: int = 0) -> float:
    """Compute remaining Euclidean path length in metres."""
    if len(path_world) - start_idx < 2:
        return 0.0
    total = 0.0
    for i in range(start_idx, len(path_world) - 1):
        x1, y1 = path_world[i]
        x2, y2 = path_world[i + 1]
        total += math.hypot(x2 - x1, y2 - y1)
    return total


def _reconstruct_path(
    came_from: dict[tuple[int, int], tuple[int, int]],
    current: tuple[int, int],
) -> list[tuple[int, int]]:
    path = [current]
    while current in came_from:
        current = came_from[current]
        path.append(current)
    path.reverse()
    return path
