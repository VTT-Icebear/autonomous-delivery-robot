"""One fixed time step shared by the 2D and 3D views. All distances are metres."""

import math

from kinematics import Pose
from robot import Robot
from world import TrueWorld


def observe(world: TrueWorld, robot: Robot, pose: Pose, left: float, right: float,
            noise: float, auto: bool) -> None:
    """Sense, update the estimate and map, then plan for the next movement."""
    encoders = world.read_encoders(left, right, noise_alpha=noise)
    rays = world.cast_rays(pose)
    robot.update_odometry(*encoders, noise_alpha=noise)
    robot.update_map(rays)
    if auto:
        reason = robot.check_replan_reason()
        if reason:
            robot.plan_path(reason)


def advance(world: TrueWorld, robot: Robot, pose: Pose, noise: float, auto: bool,
            manual: tuple[float, float] | None = None,
            target: tuple[float, float] | None = None) -> tuple[Pose, float, float, bool, bool]:
    """Act on the latest observation, then sample the new pose before rendering."""
    if not robot.last_rays:
        # First frame after launch/reset. There is no preceding wheel motion.
        observe(world, robot, pose, 0.0, 0.0, noise, auto)
    vl, vr, reached = robot.compute_wheel_commands(
        auto_mode=auto, manual_cmd=manual, target_xy=target
    )
    pose, left, right, hit = world.step(pose, vl, vr)
    observe(world, robot, pose, left, right, noise, auto)
    return pose, left, right, hit, reached


def goal_distances(pose: Pose, robot: Robot) -> tuple[float, float]:
    """Display/evaluation only. Never feed the true distance to the controller."""
    est = robot.est_pose
    return (math.dist((est.x, est.y), robot.goal_xy),
            math.dist((pose.x, pose.y), robot.goal_xy))


def drift_label(metres: float) -> str:
    """Show a small nonzero position error even when rounding would hide it."""
    mm = metres * 1000
    return "<0.1 mm" if 1e-9 < mm < 0.1 else f"{mm:.1f} mm"
