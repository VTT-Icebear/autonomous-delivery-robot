"""Headless checks. Ground truth is read here for scoring only."""

import argparse
from concurrent.futures import ProcessPoolExecutor
import csv
import math
import sys

import config
from kinematics import wrap_angle
from robot import Robot
from simulation import advance, goal_distances
from world import TrueWorld, world_to_cell


def reachable(world):
    """Independent four-neighbour flood from G. Diagonal corner cutting is forbidden."""
    reached = {world.goal_cell}
    pending = [world.goal_cell]
    while pending:
        x, y = pending.pop()
        for cell in ((x-1, y), (x+1, y), (x, y-1), (x, y+1)):
            i, j = cell
            if (cell not in reached and 0 <= i < world.cols and 0 <= j < world.rows
                    and not world.true_grid[j, i]):
                reached.add(cell)
                pending.append(cell)
    return world.start_cell in reached


def run(case):
    seed, noise, use_walls = case
    world = TrueWorld(seed)
    pose = world.get_start_pose()
    robot = Robot(pose, world.goal_cell, world.get_known_walls(), wall_correction=use_walls)
    contacts = scan_stops = 0
    position_sq = heading_sq = peak = 0.0
    for step in range(1, round(60 / config.DT) + 1):
        pose, _, _, hit, _ = advance(world, robot, pose, noise, auto=True)
        contacts += int(hit)
        scan_stops += int(robot.last_scan_stop)  # post-motion replanning may change status
        # Score the entire trajectory, even when the same goal tolerance is met.
        est = robot.est_pose
        drift = math.hypot(est.x - pose.x, est.y - pose.y)
        peak = max(peak, drift)
        position_sq += drift ** 2
        heading_sq += wrap_angle(est.theta - pose.theta) ** 2
        if robot.status == "GOAL_REACHED":
            break  # NO_PATH can be transient while the grid is still changing.

    estimated, actual = goal_distances(pose, robot)
    return dict(seed=seed, noise=noise, walls=int(use_walls), reachable=int(reachable(world)),
                status=robot.status, ticks=step, actual_m=round(actual, 6),
                estimate_m=round(estimated, 6), within_12cm=int(actual <= config.GOAL_TOLERANCE),
                in_cell=int(world_to_cell(pose.x, pose.y) == world.goal_cell),
                hit_ticks=contacts, scan_stop_ticks=scan_stops, plans=robot.replan_count,
                pos_rmse_m=round(math.sqrt(position_sq / step), 9),
                yaw_rmse_deg=round(math.degrees(math.sqrt(heading_sq / step)), 7),
                peak_drift_m=round(peak, 9),
                false_cells=int(((robot.robot_map == config.CELL_OCCUPIED) & (world.true_grid == 0)).sum()))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--first", type=int, default=0)
    parser.add_argument("--count", type=int, default=50)
    parser.add_argument("--noise", type=float, nargs="+", default=[0.0, 0.01])
    parser.add_argument("--odometry-only", action="store_true")
    parser.add_argument("--workers", type=int, default=4)
    args = parser.parse_args()
    if args.count < 1 or args.workers < 1 or not all(0 <= a <= config.ENCODER_NOISE_MAX for a in args.noise):
        parser.error("Use a positive count and worker count, and noise in [0, 0.25].")
    cases = [(s, n, not args.odometry_only) for s in range(args.first, args.first + args.count)
             for n in args.noise]
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        for index, result in enumerate(pool.map(run, cases)):
            if index == 0:
                writer = csv.DictWriter(sys.stdout, fieldnames=list(result))
                writer.writeheader()
            writer.writerow(result)
