"""Run with python -m unittest -v. No window or rendering libraries needed."""
import math
import unittest

import numpy as np

import config
from evaluate import run
from kinematics import Pose, forward_kinematics, inverse_kinematics
from planner import astar_plan, path_is_blocked
from robot import Robot
from simulation import advance, drift_label, goal_distances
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
            predicted_cov = robot.pose_cov.copy()
            robot.update_map([])
            self.assertEqual(vars(robot.est_pose), before)
            np.testing.assert_array_equal(robot.pose_cov, predicted_cov)
            self.assertEqual(robot.get_map_stats()["discovered_obs"], 0)
            robot.plan_path()
        self.assertEqual(twin.path_cells, self.robot.path_cells)
        np.testing.assert_array_equal(twin.robot_map, self.robot.robot_map)

    def test_perpendicular_wall_with_equal_independent_uncertainties(self):
        robot = self.robot
        robot.est_pose = Pose(0.77, 0.76, 0)
        # The old 50/50 result is valid when Pxx equals the range variance.
        robot.pose_cov = np.eye(3) * config.WALL_RANGE_STD ** 2
        robot.update_map([RayReading(math.pi, 0.25, True)])
        self.assertAlmostEqual(robot.est_pose.x, 0.76)
        self.assertAlmostEqual(robot.est_pose.y, 0.76)
        self.assertAlmostEqual(robot.est_pose.theta, 0.0)
        self.assertAlmostEqual(robot.pose_cov[0, 0], config.WALL_RANGE_STD ** 2 / 2, places=14)
        robot.wall_correction = False
        robot.update_map([RayReading(math.pi, 0.24, True)])
        self.assertAlmostEqual(robot.est_pose.x, 0.76)

    def test_max_range_includes_partial_last_step(self):
        w = TrueWorld(num_obstacles=0)
        hit = w.cast_rays(Pose(4.01, 3.25, 0), num_rays=1)[0]
        self.assertTrue(hit.hit)
        self.assertAlmostEqual(hit.distance, 2.49)
        self.assertFalse(w.cast_rays(Pose(3.99, 3.25, 0), num_rays=1)[0].hit)

    def test_max_range_is_inclusive_in_both_directions(self):
        w = TrueWorld(num_obstacles=0)
        for pose in (Pose(3.0, 2.25, math.pi), Pose(7.0, 4.75, 0)):
            with self.subTest(pose=pose):
                ray = w.cast_rays(pose, num_rays=1)[0]
                self.assertTrue(ray.hit)
                self.assertEqual(ray.distance, 2.5)
                self.assertFalse(w.cast_rays(pose, num_rays=1, max_range=2.499)[0].hit)
        # The endpoint is on the left wall even though cos(120°) rounds above -0.5.
        oblique = Pose(1.75, 1.0, 2 * math.pi / 3)
        self.assertTrue(w.cast_rays(oblique, num_rays=1)[0].hit)
        self.assertFalse(w.cast_rays(oblique, num_rays=1, max_range=2.499)[0].hit)

    def test_exact_corner_does_not_traverse_either_side_cell(self):
        w = TrueWorld(num_obstacles=0)
        w.true_grid[3, 4] = w.true_grid[4, 3] = 1
        for angle in (math.pi / 4, math.pi / 4 - 0.0001, math.pi / 4 + 0.0001):
            pose = Pose(0.75, 0.75, angle)
            ray = w.cast_rays(pose, num_rays=1)[0]
            self.assertEqual(ray.hit, angle != math.pi / 4)

    def test_ray_grazes_a_crate_between_samples(self):
        w = TrueWorld(num_obstacles=0)
        for col, row, dx, dy in [(3, 1, 0.75, 0.249), (1, 3, 0.249, 0.75)]:
            w.true_grid[row, col] = 1
            pose = Pose(0.75, 0.75, math.atan2(dy, dx))
            hit = w.cast_rays(pose, num_rays=1)[0]
            self.assertTrue(hit.hit)
            self.assertAlmostEqual(hit.distance, math.hypot(dx, dy))
            w.true_grid[row, col] = 0

    def test_large_ray_step_cannot_skip_a_whole_cell(self):
        w = TrueWorld(seed=9)
        x = math.nextafter(1.5, 0.0)
        pose = Pose(x, 0.75, 0)
        self.assertTrue(w.obstacle_grid[1, 4])
        self.assertFalse(w.collides(x, pose.y))
        for step in (config.SENSOR_RAY_STEP, config.CELL_SIZE, 2 * config.CELL_SIZE):
            with self.subTest(step=step):
                ray = w.cast_rays(pose, num_rays=1, step=step)[0]
                self.assertTrue(ray.hit)
                self.assertAlmostEqual(ray.distance, 2.0 - x)

    def test_known_wall_blocks_free_and_hit_updates(self):
        robot = self.robot
        robot.est_pose = Pose(2.25, 3.25, 0)
        for hit in (True, False):
            for _ in range(6):
                robot.update_map([RayReading(0, 1.75, hit)])
        self.assertEqual(robot.robot_map[6, 5], config.CELL_FREE)
        self.assertEqual(robot.robot_map[6, 6], config.CELL_OCCUPIED)
        self.assertTrue(np.all(robot.robot_map[6, 7:9] == config.CELL_UNKNOWN))

    def test_grazing_known_wall_does_not_map_behind_it(self):
        walls = self.world.get_known_walls()
        walls[1, 3] = 1
        r = Robot(self.start, self.world.goal_cell, walls, wall_correction=False)
        angle = math.atan2(0.249, 0.75)
        # The projected beam clips a known wall for just over 1 mm.
        ray = RayReading(angle, 1.25 / math.cos(angle), True)
        for _ in range(4):
            r.update_map([ray])
        self.assertEqual(r.robot_map[1, 3], config.CELL_OCCUPIED)
        self.assertTrue(np.all(r.robot_map[2, 3:5] == config.CELL_UNKNOWN))

    def test_ambiguous_hit_never_clears_the_endpoint(self):
        w = TrueWorld(num_obstacles=0)
        w.true_grid[1, 3] = 1
        rays = w.cast_rays(self.start)
        for offset in (-0.10, -0.05, 0.05, 0.10, 0.20):
            with self.subTest(offset=offset):
                pose = Pose(self.start.x + offset, self.start.y, 0)
                r = Robot(pose, w.goal_cell, w.get_known_walls(), wall_correction=False)
                r.update_map([rays[0]])
                self.assertEqual(r.robot_map[1, 3], config.CELL_UNKNOWN)
                for _ in range(3):
                    r.update_map(rays)
                self.assertEqual(r.robot_map[1, 3], config.CELL_OCCUPIED)
                self.assertEqual(r.robot_map[1, 4], config.CELL_UNKNOWN)
                self.assertEqual(r._evidence[1, 3], 3)  # one vote per scan
                self.assertFalse(np.any((r.robot_map == config.CELL_OCCUPIED) & (w.true_grid == 0)))
                self.assertEqual(r.est_pose, pose)

    def test_two_beams_can_identify_horizontal_face_across_scan_boundary(self):
        w = TrueWorld(num_obstacles=0)
        w.true_grid[3, 1] = 1
        pose = Pose(0.75, 0.75, math.pi / 2)
        rays = w.cast_rays(pose)
        r = Robot(Pose(0.75, 0.84, pose.theta), w.goal_cell, w.get_known_walls(), wall_correction=False)
        for _ in range(3):
            r.update_map([rays[0], RayReading(math.pi, 0.25, False), rays[-1]])
        self.assertEqual(r.robot_map[3, 1], config.CELL_OCCUPIED)
        self.assertEqual(r.robot_map[4, 1], config.CELL_UNKNOWN)

    def test_grazing_miss_does_not_clear_the_corner_cell(self):
        r = self.robot
        r.update_map([RayReading(math.atan2(0.249, 0.75), 1.0, False)])
        self.assertEqual(r.robot_map[1, 3], config.CELL_UNKNOWN)
        self.assertEqual(r.robot_map[1, 2], config.CELL_FREE)

    def test_drift_display_distinguishes_small_errors_from_zero(self):
        self.assertEqual(drift_label(0.0), "0.0 mm")
        self.assertEqual(drift_label(0.000014), "<0.1 mm")
        self.assertEqual(drift_label(0.01061), "10.6 mm")

    def test_scan_can_stop_one_command_without_inventing_a_wall(self):
        r = Robot(self.start, (5, 1), self.world.get_known_walls())
        self.assertTrue(r.plan_path())
        before = r.robot_map.copy()
        r.last_rays = [RayReading(0, 0.18, True)]
        self.assertEqual(r.compute_wheel_commands()[:2], (0, 0))
        self.assertEqual(r.status, "SCAN_STOP")
        self.assertIsNone(r.check_replan_reason())
        np.testing.assert_array_equal(r.robot_map, before)
        # An equally close surface behind the robot should not stop forward motion.
        r.last_rays = [RayReading(math.pi, 0.18, True)]
        left, right, _ = r.compute_wheel_commands()
        self.assertGreater(min(left, right), 0)
        self.assertEqual(r.status, "NAVIGATING")
        self.assertEqual(r.replan_count, 1)

    def test_stop_still_counts_when_the_scan_triggers_a_replan(self):
        w = TrueWorld(num_obstacles=0)
        w.true_grid[1, 3] = 1
        pose = Pose(1.315, 0.75, 0)
        r = Robot(pose, (5, 1), w.get_known_walls())
        for expected in ("SCAN_STOP", "NAVIGATING"):
            pose, left, right, hit, _ = advance(w, r, pose, 0.0, True)
            self.assertEqual((left, right, hit), (0, 0, False))
            self.assertEqual(r.status, expected)
            self.assertTrue(r.last_scan_stop)
        self.assertNotIn((3, 1), r.path_cells)
        r.compute_wheel_commands(manual_cmd=(-0.1, 0.0))
        self.assertFalse(r.last_scan_stop)

    def test_blocked_first_leg_can_revisit_skipped_centre_only_once(self):
        r = Robot(self.start, (5, 1), self.world.get_known_walls())
        self.assertTrue(r.plan_path())
        self.assertEqual(r.waypoint_idx, 1)
        original_map = r.robot_map.copy()
        r.est_pose = Pose(0.92, 0.75, 0.0)
        r.last_rays = [RayReading(0, 0.18, True)]
        self.assertEqual(r.compute_wheel_commands()[:2], (0, 0))
        reason = r.check_replan_reason()
        self.assertEqual(reason, "Recenter after scan stop")
        self.assertTrue(r.plan_path(reason))
        self.assertEqual(r.waypoint_idx, 0)
        self.assertEqual(r.path_world[0], (0.75, 0.75))
        # After following the centre waypoint, the same stop cannot loop.
        r.est_pose = Pose(0.75, 0.75, 0.0)
        r.compute_wheel_commands()
        self.assertEqual(r.waypoint_idx, 1)
        r.est_pose = Pose(0.92, 0.75, 0.0)
        r.compute_wheel_commands()
        self.assertIsNone(r.check_replan_reason())
        np.testing.assert_array_equal(r.robot_map, original_map)

    def test_corner_after_sharp_replan_recovers_without_contact(self):
        for seed, noise in ((263, 0.06), (395, 0.01)):
            with self.subTest(seed=seed, noise=noise):
                result = run((seed, noise, True))
                self.assertEqual(result["status"], "GOAL_REACHED")
                self.assertEqual(result["within_12cm"], 1)
                self.assertEqual(result["hit_ticks"], 0)
                self.assertEqual(result["false_cells"], 0)

    def test_local_steering_turns_away_and_leaves_distant_hits_alone(self):
        r = Robot(self.start, (5, 1), self.world.get_known_walls())
        r.plan_path()
        base = r.compute_wheel_commands()
        for side in (-1, 1):
            r.last_rays = [RayReading(side * math.pi / 2, 0.19, True)]
            left, right, _ = r.compute_wheel_commands()
            self.assertLess(side * (right - left), 0)
            self.assertLessEqual(max(abs(left), abs(right)), config.V_MAX)
            r.last_rays = [RayReading(side * math.pi / 2, 0.25, True)]
            self.assertEqual(r.compute_wheel_commands(), base)
        r.last_rays = [RayReading(0, config.ROBOT_RADIUS, True)]
        self.assertEqual(r._avoid_contact(-0.25, 0.25), (-0.25, 0.25))

    def test_can_leave_a_wall_when_already_inside_the_clearance_buffer(self):
        pose = Pose(0.75, 0.665, 0)
        self.assertFalse(self.world.collides(pose.x, pose.y))
        r = Robot(pose, self.world.goal_cell, self.world.get_known_walls())
        for _ in range(20):
            pose, _, _, hit, _ = advance(self.world, r, pose, 0.0, True)
            self.assertFalse(hit)
        self.assertGreater(pose.x, 1.0)
        self.assertGreater(pose.y, 0.7)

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

    def test_invalid_estimate_does_not_write_map_or_keep_driving(self):
        r = self.robot
        r.wall_correction = False
        self.assertTrue(r.plan_path())
        before = r.robot_map.copy()
        for x in (0.49, -0.2, config.WORLD_W + 0.1):
            with self.subTest(x=x):
                r.est_pose = Pose(x, 0.75, 0)
                self.assertFalse(r.update_map(self.world.cast_rays(self.start)))
                self.assertFalse(r.plan_path())
                self.assertEqual(r.status, "POSE_INVALID")
                self.assertEqual(r.path_world, [])
                self.assertIsNone(r.check_replan_reason())
                self.assertEqual(r.compute_wheel_commands()[:2], (0, 0))
                self.assertEqual(r.compute_wheel_commands(target_xy=(2, 1))[:2], (0, 0))
                np.testing.assert_array_equal(r.robot_map, before)
                self.assertFalse(r._evidence.any())
        self.assertEqual(r.replan_count, 1)
        r.reset(self.start)
        self.assertEqual(r.status, "NAVIGATING")
        self.assertTrue(r.plan_path())

    def test_manual_recovery_after_wheel_slip_at_wall(self):
        r = self.robot
        r.wall_correction = False
        pose = self.start
        for _ in range(18):
            pose, *_ = advance(self.world, r, pose, 0.01, False, (-0.70, 0))
        self.assertEqual(r.status, "POSE_INVALID")
        self.assertFalse(r.plan_path())
        stopped, left, right, *_ = advance(self.world, r, pose, 0.01, True)
        self.assertEqual((left, right), (0, 0))
        self.assertEqual(stopped, pose)
        for _ in range(5):
            pose, *_ = advance(self.world, r, pose, 0.01, False, (0.70, 0))
        self.assertTrue(r.plan_path())
        self.assertEqual(r.status, "NAVIGATING")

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
