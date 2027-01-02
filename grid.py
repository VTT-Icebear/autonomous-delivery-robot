"""Geometry shared by the range sensor and mapping. No map data lives here."""

import math
from collections.abc import Iterator

# Tolerance for metre-scale grid intersections, far below any mapped distance.
_EPS = 1e-12


def ray_cells(ox: float, oy: float, dx: float, dy: float, distance: float,
              step: float, cell_size: float) -> Iterator[tuple[int, int, float, float]]:
    """Yield (column, row, entry, exit) along a unit ray, in metres.

    A sample can cross one grid line per axis. A full-cell step can round past
    an entire cell at a boundary, so keep a factor of two in reserve.
    """
    if step <= 0:
        raise ValueError("Ray step must be positive")
    step = min(step, cell_size / 2)
    # At a grid line, include the cell in the direction of travel. This also
    # counts a wall exactly at maximum range when looking left or down.
    dx = 0.0 if abs(dx) < 1e-15 else dx
    dy = 0.0 if abs(dy) < 1e-15 else dy
    col = math.floor(ox / cell_size) if dx >= 0 else math.ceil(ox / cell_size) - 1
    row = math.floor(oy / cell_size) if dy >= 0 else math.ceil(oy / cell_size) - 1
    entry = sample = 0.0
    while sample < distance:
        sample = min(sample + step, distance)
        x, y = (ox + sample * dx) / cell_size, (oy + sample * dy) / cell_size
        if sample == distance:
            # A trigonometric value such as cos(120 degrees) may fall just
            # short of the final boundary. Only snap moving coordinates.
            if dx and abs(x - round(x)) * cell_size <= _EPS:
                x = round(x)
            if dy and abs(y - round(y)) * cell_size <= _EPS:
                y = round(y)
        nc = math.floor(x) if dx >= 0 else math.ceil(x) - 1
        nr = math.floor(y) if dy >= 0 else math.ceil(y) - 1
        if (nc, nr) == (col, row):
            continue

        tx = (max(nc, col) * cell_size - ox) / dx if nc != col else math.inf
        ty = (max(nr, row) * cell_size - oy) / dy if nr != row else math.inf
        first = max(entry, min(sample, tx, ty))
        if first - entry > _EPS:
            yield col, row, entry, first
        entry = first
        if nc != col and nr != row and abs(tx - ty) > _EPS:
            # A ray can graze a side cell between two samples. At an exact
            # corner (tx == ty), neither side cell has positive length.
            side = (nc, row) if tx < ty else (col, nr)
            entry = max(first, min(sample, max(tx, ty)))
            yield side[0], side[1], first, entry
        col, row = nc, nr
    yield col, row, entry, distance
