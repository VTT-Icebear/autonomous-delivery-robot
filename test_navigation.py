"""Run with python -m unittest -v. No window or rendering libraries needed."""
import math
import unittest

import numpy as np

import config
from evaluate import run
from kinematics import Pose, forward_kinematics, inverse_kinematics
from planner import astar_plan, path_is_blocked
from robot import Robot
from simulation import advance, goal_distances
from world import RayReading, TrueWorld


class NavigationTests(unittest.TestCase):
    def setUp(self):
        self.world = TrueWorld(seed=42)
        self.start = self.world.get_start_pose()
        self.robot = Robot(self.start, self.world.goal_cell, self.world.get_known_walls())

    def test_equal_and_opposite_wheels(self):
        straight = forward_kinematics(self.start, 1, 1)
        self.assertAlmostEqual(straight.x - self.start.x, config.DT)
        self.assertEqual(straight.y, self.start.y)
        left, right = inverse_kinematics(0, 2)
        self.assertAlmostEqual(left, -right)
        turn = forward_kinematics(self.start, left, right)
        self.assertEqual((turn.x, turn.y), (self.start.x, self.start.y))
        self.assertAlmostEqual(turn.theta, 2 * config.DT)

    def test_same_tick_sensors_and_reset(self):
        pose = self.start
        for _ in range(60):
            pose, *_ = advance(self.world, self.robot, pose, 0.0, True)
            self.assertEqual(self.robot.last_rays, self.world.cast_rays(pose))
            for coord in ('x', 'y', 'theta'):
                self.assertAlmostEqual(getattr(pose, coord), getattr(self.robot.est_pose, coord))
        self.robot.reset(self.start)
        self.assertEqual(self.robot.last_rays, [])
        self.assertEqual(self.robot.replan_count, 0)
        self.assertFalse(self.robot._evidence.any())

    def test_no_rays_no_correction_or_hidden_information(self):
        other = TrueWorld(seed=7)
        self.assertFalse(np.array_equal(other.true_grid, self.world.true_grid))
        twin = Robot(self.start, other.goal_cell, other.get_known_walls())
        for robot in (self.robot, twin):
            robot.update_odometry(0.8, 1.0)
            before = vars(robot.est_pose).copy()
            robot.update_map([])
            self.assertEqual(vars(robot.est_pose), before)
            self.assertEqual(robot.get_map_stats()["discovered_obs"], 0)
            robot.plan_path()
        self.assertEqual(twin.path_cells, self.robot.path_cells)
        np.testing.assert_array_equal(twin.robot_map, self.robot.robot_map)

    def test_wall_measurement_only_corrects_observed_axis(self):
        robot = self.robot
        robot.est_pose = Pose(0.77, 0.76, 0)
        robot.update_map([RayReading(math.pi, 0.25, True)])
        self.assertAlmostEqual(robot.est_pose.x, 0.76)
        self.assertAlmostEqual(robot.est_pose.y, 0.76)
        robot.wall_correction = False
        robot.update_map([RayReading(math.pi, 0.25, True)])
        self.assertAlmostEqual(robot.est_pose.x, 0.76)

    def test_max_range_includes_partial_last_step(self):
        w = TrueWorld(num_obstacles=0)
        hit = w.cast_rays(Pose(4.01, 3.25, 0), num_rays=1)[0]
        self.assertTrue(hit.hit)
        self.assertAlmostEqual(hit.distance, 2.49)
        self.assertFalse(w.cast_rays(Pose(3.99, 3.25, 0), num_rays=1)[0].hit)

    def test_ray_grazes_a_crate_between_samples(self):
        w = TrueWorld(num_obstacles=0)
        for col, row, dx, dy in [(3, 1, 0.75, 0.249), (1, 3, 0.249, 0.75)]:
            w.true_grid[row, col] = 1
            pose = Pose(0.75, 0.75, math.atan2(dy, dx))
            hit = w.cast_rays(pose, num_rays=1)[0]
            self.assertTrue(hit.hit)
            self.assertAlmostEqual(hit.distance, math.hypot(dx, dy))
            w.true_grid[row, col] = 0

    def test_known_wall_blocks_free_and_hit_updates(self):
        robot = self.robot
        robot.est_pose = Pose(2.25, 3.25, 0)
        for hit in (True, False):
            for _ in range(6):
                robot.update_map([RayReading(0, 1.75, hit)])
        self.assertEqual(robot.robot_map[6, 5], config.CELL_FREE)
        self.assertEqual(robot.robot_map[6, 6], config.CELL_OCCUPIED)
        self.assertTrue(np.all(robot.robot_map[6, 7:9] == config.CELL_UNKNOWN))

    def test_hidden_box_changes_path_only_after_observation(self):
        w = TrueWorld(num_obstacles=0)
        w.true_grid[1, 3] = 1  # Test fixture, deliberately withheld from the robot.
        robot = Robot(self.start, (5, 1), w.get_known_walls())
        robot.plan_path()
        self.assertIn((3, 1), robot.path_cells)
        self.assertEqual(robot.robot_map[1, 3], config.CELL_UNKNOWN)
        for _ in range(3):
            robot.update_map(w.cast_rays(self.start, num_rays=1))
        self.assertEqual(robot.robot_map[1, 3], config.CELL_OCCUPIED)
        self.assertEqual(robot.robot_map[1, 4], config.CELL_UNKNOWN)
        self.assertEqual(robot.check_replan_reason(), "Obstacle blocked path")
        self.assertTrue(robot.plan_path())
        self.assertNotIn((3, 1), robot.path_cells)

    def test_incoming_diagonal_checks_both_sides_but_not_old_edges(self):
        path = [(1, 1), (2, 2), (3, 3)]
        for side in [(1, 2), (2, 1)]:
            grid = np.zeros((5, 5), dtype=int)
            grid[side] = 1
            self.assertTrue(path_is_blocked(grid, path, 1))
            self.assertFalse(path_is_blocked(grid, path, 2))
            self.assertNotEqual(astar_plan(grid, path[0], path[1]), path[:2])

    def test_no_path_and_recovery(self):
        r = Robot(self.start, (2, 2), self.world.get_known_walls())
        r.robot_map[1, 2] = r.robot_map[2, 1] = 1
        self.assertFalse(r.plan_path())
        self.assertEqual(r.compute_wheel_commands()[:2], (0, 0))
        self.assertIsNone(r.check_replan_reason())
        for _ in range(5):
            r.update_map([RayReading(0, 1.0, False)])
        self.assertEqual(r.check_replan_reason(), "Map updated (retry)")
        self.assertTrue(r.plan_path())

    def test_display_does_not_drive_arrival(self):
        self.robot.est_pose = Pose(*self.world.goal_xy, 0)
        self.robot.plan_path()
        self.robot.compute_wheel_commands()
        estimated, actual = goal_distances(self.start, self.robot)
        self.assertEqual(estimated, 0)
        self.assertGreater(actual, config.GOAL_TOLERANCE)
        self.assertEqual(self.robot.status, "GOAL_REACHED")

    def test_seed_regressions(self):
        for seed in (2, 3, 7, 24, 42):
            with self.subTest(seed=seed):
                result = run((seed, 0.01, True))
                self.assertEqual(result["hit_ticks"], 0)
                self.assertEqual(result["reachable"], int(seed != 3))
                self.assertEqual(result["status"], "NO_PATH" if seed == 3 else "GOAL_REACHED")
                self.assertEqual(result["within_12cm"], result["reachable"])


if __name__ == "__main__":
    unittest.main()
