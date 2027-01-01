"""R1: Differential-drive forward kinematics, inverse kinematics, and controller.

Coordinate convention (standard right-handed math coordinates):
- +X points right (metres)
- +Y points up (metres)
- theta = 0 faces +X; positive theta rotates counter-clockwise (CCW, turning left)
"""

from __future__ import annotations

from dataclasses import dataclass
import math

import config


@dataclass
class Pose:
    """2D robot pose in metres and radians."""

    x: float
    y: float
    theta: float


def wrap_angle(angle: float) -> float:
    """Normalize an angle in radians to the range [-pi, pi)."""
    return (angle + math.pi) % (2.0 * math.pi) - math.pi


def forward_kinematics(
    pose: Pose,
    v_l: float,
    v_r: float,
    wheelbase: float = config.WHEELBASE_L,
    dt: float = config.DT,
) -> Pose:
    """Compute the next robot pose from left/right wheel linear speeds (m/s).

    Equations:
        v     = (v_r + v_l) / 2
        omega = (v_r - v_l) / L

    Uses midpoint (RK2) integration for accurate curved trajectories:
        theta_mid = theta + 0.5 * omega * dt
        x_new     = x + v * cos(theta_mid) * dt
        y_new     = y + v * sin(theta_mid) * dt
        theta_new = wrap(theta + omega * dt)
    """
    v = 0.5 * (v_r + v_l)
    omega = (v_r - v_l) / wheelbase

    theta_mid = pose.theta + 0.5 * omega * dt
    new_x = pose.x + v * math.cos(theta_mid) * dt
    new_y = pose.y + v * math.sin(theta_mid) * dt
    new_theta = wrap_angle(pose.theta + omega * dt)

    return Pose(new_x, new_y, new_theta)


def inverse_kinematics(
    v: float,
    omega: float,
    wheelbase: float = config.WHEELBASE_L,
    v_max: float = config.V_MAX,
) -> tuple[float, float]:
    """Convert desired linear speed v (m/s) and turn rate omega (rad/s)
    into left/right wheel linear speeds (v_l, v_r) in m/s.

    Equations:
        v_l = v - (omega * L) / 2
        v_r = v + (omega * L) / 2

    If either wheel exceeds v_max, both wheels are scaled down proportionally
    so the turning radius (v / omega) is preserved.
    """
    v_l = v - 0.5 * omega * wheelbase
    v_r = v + 0.5 * omega * wheelbase

    peak = max(abs(v_l), abs(v_r))
    if peak > v_max and peak > 0.0:
        scale = v_max / peak
        v_l *= scale
        v_r *= scale

    return v_l, v_r


def go_to_point_controller(
    pose: Pose,
    target_xy: tuple[float, float],
    wheelbase: float = config.WHEELBASE_L,
    v_max: float = config.V_MAX,
    v_cruise: float = config.V_CRUISE,
    k_v: float = config.K_V,
    k_omega: float = config.K_OMEGA,
    rotate_threshold: float = config.ROTATE_THRESHOLD,
    goal_tolerance: float = config.GOAL_TOLERANCE,
    slow_down: bool = True,
) -> tuple[float, float, bool]:
    """Drive toward a 2D target point using a Rotate-then-Drive controller.

    Args:
        slow_down: If True (final goal), smoothly decelerate near the point.
                   If False (intermediate path waypoint), maintain cruising speed
                   when aligned so motion down corridors is smooth.

    Returns:
        (v_l, v_r, reached): wheel speeds in m/s and whether the target is reached.
    """
    dx = target_xy[0] - pose.x
    dy = target_xy[1] - pose.y
    dist = math.hypot(dx, dy)

    if dist <= goal_tolerance:
        return 0.0, 0.0, True

    desired_theta = math.atan2(dy, dx)
    angle_err = wrap_angle(desired_theta - pose.theta)

    if abs(angle_err) > rotate_threshold:
        # Heading error is large: rotate in place first
        v = 0.0
        omega = max(-config.OMEGA_MAX, min(config.OMEGA_MAX, k_omega * angle_err))
    else:
        # Heading is roughly aligned: drive forward while steering smoothly
        base_v = min(v_cruise, k_v * dist) if slow_down else v_cruise
        v = base_v * math.cos(angle_err)
        omega = max(-config.OMEGA_MAX, min(config.OMEGA_MAX, k_omega * angle_err))

    v_l, v_r = inverse_kinematics(v, omega, wheelbase=wheelbase, v_max=v_max)
    return v_l, v_r, False
