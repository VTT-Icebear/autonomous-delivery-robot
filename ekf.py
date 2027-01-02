"""Lecture 6, slides 35–38. Extended Kalman filter for (x, y, heading).

R is the motion covariance, Q the range covariance, as in slide 37.
The filter only needs wheel readings and matched wall ranges.
"""
import math
from typing import NamedTuple

import numpy as np

import config
from kinematics import Pose, wrap_angle


def motion_jacobians(theta: float, left: float, right: float) -> tuple[np.ndarray, np.ndarray]:
    """Derivatives of the midpoint motion model in kinematics.py.

    left and right are wheel travel in metres over this step, not speeds.
    G differentiates with respect to pose, V with respect to wheel travel.
    """
    L = config.WHEELBASE_L
    mid = theta + (right - left) / (2 * L)
    c, s = math.cos(mid), math.sin(mid)
    distance = (right + left) / 2
    dx, dy = distance * c, distance * s
    G = np.array([[1, 0, -dy],
                  [0, 1,  dx],
                  [0, 0,   1]])
    V = np.array([[(c + dy / L) / 2, (c - dy / L) / 2],
                  [(s - dx / L) / 2, (s + dx / L) / 2],
                  [-1 / L, 1 / L]])
    return G, V


def predict_covariance(cov: np.ndarray, theta: float, left: float, right: float,
                       noise_alpha: float) -> np.ndarray:
    """Propagate pose uncertainty using measured travel and the noise setting."""
    G, V = motion_jacobians(theta, left, right)
    # Allow for wheel slip even with ideal encoders. No motion adds no noise.
    variance_ratio = noise_alpha ** 2 + config.WHEEL_MODEL_STD ** 2
    wheel_cov = variance_ratio * np.diag([left ** 2, right ** 2])
    R = V @ wheel_cov @ V.T
    return G @ cov @ G.T + R


class WallReading(NamedTuple):
    residual: float                   # measured range z minus predicted range h
    jacobian: tuple[float, float, float]  # one row of H


def wall_range(pose: Pose, bearing: float, axis: str, line: float
               ) -> tuple[float, tuple[float, float, float]]:
    """Predict one range and its derivatives for a non-grazing wall hit."""
    angle = pose.theta + bearing
    c, s = math.cos(angle), math.sin(angle)
    if axis == 'x':  # vertical wall at x = line
        h = (line - pose.x) / c
        return h, (-1 / c, 0.0, h * s / c)
    # horizontal wall at y = line
    h = (line - pose.y) / s
    return h, (0.0, -1 / s, -h * c / s)


def correct(pose: Pose, cov: np.ndarray, readings: list[WallReading]
            ) -> tuple[Pose, np.ndarray]:
    """One joint measurement update. All rays use the same predicted pose."""
    if not readings:
        return pose, cov
    H = np.array([r.jacobian for r in readings])
    residual = np.array([r.residual for r in readings])
    Q = config.WALL_RANGE_STD ** 2 * np.eye(len(readings))
    # K = cov Hᵀ (H cov Hᵀ + Q)⁻¹. Solve the system without forming an inverse.
    S = H @ cov @ H.T + Q
    K = np.linalg.solve(S, H @ cov).T
    dx, dy, turn = (K @ residual).tolist()
    updated = Pose(pose.x + dx, pose.y + dy, wrap_angle(pose.theta + turn))
    new_cov = (np.eye(3) - K @ H) @ cov
    # The two triangles are identical in exact arithmetic.
    return updated, (new_cov + new_cov.T) / 2
