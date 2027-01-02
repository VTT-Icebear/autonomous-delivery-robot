"""Small, reproducible checks for the two steps on lecture 6, slide 37."""
import math
import unittest
from unittest.mock import patch

import numpy as np

import config
import ekf
from kinematics import Pose, forward_kinematics, wrap_angle
from robot import Robot
from simulation import advance, observe
from world import RayReading, TrueWorld


def numerical_derivative(function, point):
    """Independent check: perturb one input at a time in both directions."""
    eps = 1e-6
    point = np.asarray(point, dtype=float)
    return np.column_stack([
        (function(point + step) - function(point - step)) / (2 * eps)
        for step in eps * np.eye(len(point))
    ])


class FilterTests(unittest.TestCase):
    def setUp(self):
        self.world = TrueWorld(num_obstacles=0)
        self.pose = self.world.get_start_pose()
        self.robot = Robot(self.pose, self.world.goal_cell, self.world.get_known_walls())

    def test_motion_derivatives_match_actual_kinematics(self):
        def model(q):
            p = forward_kinematics(Pose(*q[:3]), q[3] / config.DT, q[4] / config.DT)
            return np.array([p.x, p.y, p.theta])

        for left, right in [(0.02, 0.02), (-0.01, 0.01), (0.007, 0.018), (0.0, -0.02)]:
            q = [1.2, 1.4, -0.7, left, right]
            G, V = ekf.motion_jacobians(*q[2:])
            actual = numerical_derivative(model, q)
            np.testing.assert_allclose(np.column_stack((G, V)), actual, atol=1e-8)

    def test_range_derivatives_and_signs_on_all_four_sides(self):
        for axis, line, angle in [('x', 0.5, 2.8), ('x', 3.0, 0.5),
                                  ('y', 0.5, -1.1), ('y', 3.0, 2.1)]:
            q = [1.2, 1.3, 0.2]
            bearing = angle - q[2]

            def model(state):
                return np.array([ekf.wall_range(Pose(*state), bearing, axis, line)[0]])

            h, derivative = ekf.wall_range(Pose(*q), bearing, axis, line)
            self.assertGreater(h, 0)
            np.testing.assert_allclose(derivative, numerical_derivative(model, q)[0], atol=1e-8)

    def test_gain_follows_uncertainty_and_keeps_unobserved_axes(self):
        # Looking left, h = x - 0.5 m, z = 0.25 m. Check K = Pxx / (Pxx + Q).
        q = config.WALL_RANGE_STD ** 2
        for ratio, gain in ((0, 0), (0.25, 0.2), (1, 0.5), (4, 0.8)):
            with self.subTest(ratio=ratio):
                r = self.robot
                r.reset(Pose(0.77, 0.76, 0.0))
                r.pose_cov = np.diag([ratio * q, q, q])
                r.update_map([RayReading(math.pi, 0.25, True)])
                self.assertEqual(r.last_wall_count, 1)
                self.assertAlmostEqual(r.est_pose.x, 0.77 - gain * 0.02)
                self.assertAlmostEqual(r.est_pose.y, 0.76)
                self.assertAlmostEqual(r.est_pose.theta, 0)
                expected = np.diag([(1 - gain) * ratio * q, q, q])
                np.testing.assert_allclose(r.pose_cov, expected, atol=1e-15)

    def test_known_crate_blocks_a_plausible_but_false_wall_match(self):
        # With 10 cm of lateral drift, a crate corner projects onto a wall behind it.
        w = self.world
        w.true_grid[2, 3] = w.true_grid[2, 4] = w.wall_grid[2, 4] = 1
        actual = Pose(0.75, 0.75, math.atan(0.25 / 1.237))
        predicted = Pose(0.75, 0.85, actual.theta)
        r = Robot(predicted, w.goal_cell, w.get_known_walls())
        r.robot_map[2, 3] = config.CELL_OCCUPIED
        r.pose_cov = np.eye(3) * 0.001
        before = r.pose_cov.copy()
        rays = w.cast_rays(actual, num_rays=1)
        face = r._surface_hit(rays[0], config.WALL_MATCH_MARGIN)
        self.assertEqual(face.cell, (4, 2))
        h, _ = ekf.wall_range(predicted, 0.0, face.axis, face.line)
        self.assertLess(abs(h - rays[0].distance), config.WALL_MATCH_MARGIN)
        self.assertFalse(r._first_visible_hit(rays[0], h, face.cell))
        r.update_map(rays)
        self.assertEqual(r.last_wall_count, 0)
        self.assertEqual(r.est_pose, predicted)
        np.testing.assert_array_equal(r.pose_cov, before)
        self.assertEqual(r.last_rays, rays)  # still available for obstacle avoidance

    def test_wall_gate_is_separate_from_mapping_and_checks_slant_distance(self):
        r = self.robot
        r.pose_cov = np.eye(3) * 0.001
        # A perpendicular miss by 5 cm can still identify the known left wall.
        ray = RayReading(math.pi, 0.20, True)
        self.assertIsNone(r._surface_hit(ray))
        self.assertEqual(r._surface_hit(ray, config.WALL_MATCH_MARGIN).cell, (0, 1))
        r.update_map([ray])
        self.assertEqual(r.last_wall_count, 1)
        # An oblique ray can land close to the line but miss in range by 10 cm.
        r.reset(Pose(0.75, 0.90, 0.0))
        ray = RayReading(2 * math.pi / 3, 0.40, True)
        self.assertEqual(r._surface_hit(ray, config.WALL_MATCH_MARGIN).cell, (0, 2))
        r.update_map([ray])
        self.assertEqual(r.last_wall_count, 0)

    def test_misses_crates_and_corners_are_not_wall_observations(self):
        r = self.robot
        r.pose_cov = np.eye(3) * 0.001
        before = r.pose_cov.copy()
        r.update_map([RayReading(math.pi, 0.25, False), RayReading(0, 0.75, True),
                      RayReading(-3 * math.pi / 4, math.sqrt(2) / 4, True)])
        self.assertEqual(r.last_wall_count, 0)
        self.assertEqual(r.est_pose, self.pose)
        np.testing.assert_array_equal(r.pose_cov, before)

    def test_repeated_ray_and_stationary_scan_do_not_multiply_evidence(self):
        r = self.robot
        r.pose_cov = np.eye(3) * 0.001
        ray = RayReading(math.pi, 0.25, True)
        r.update_map([ray] * 8)
        self.assertEqual(r.last_wall_count, 1)
        after = r.pose_cov.copy()
        for _ in range(5):
            r.update_odometry(0.0, 0.0)
            r.update_map([ray] * 8)
        np.testing.assert_array_equal(r.pose_cov, after)

    def test_two_separated_rays_on_one_wall_leave_along_wall_position_uncertain(self):
        r = self.robot
        r.pose_cov = np.eye(3) * 0.001
        rays = [RayReading(math.pi + a, 0.25 / math.cos(a), True)
                for a in (-0.55, -0.2, 0, 0.2, 0.55)]
        r.update_map(rays)
        self.assertEqual(r.last_wall_count, 2)
        self.assertLess(r.pose_cov[0, 0], 0.001)
        self.assertLess(r.pose_cov[2, 2], 0.001)
        self.assertAlmostEqual(r.pose_cov[1, 1], 0.001)

    def test_corner_view_corrects_position_and_heading_across_pi(self):
        actual = Pose(0.75, 0.75, math.pi - 0.008)
        r = self.robot
        r.est_pose = Pose(0.764, 0.738, wrap_angle(actual.theta + 0.01))
        r.pose_cov = np.eye(3) * 0.001
        r.update_map(self.world.cast_rays(actual))
        self.assertGreaterEqual(r.last_wall_count, 2)
        self.assertLess(math.hypot(r.est_pose.x - actual.x, r.est_pose.y - actual.y), 0.001)
        self.assertLess(abs(wrap_angle(r.est_pose.theta - actual.theta)), 0.001)
        self.assertTrue(-math.pi <= r.est_pose.theta < math.pi)

    def test_noise_setting_and_reset_reach_prediction(self):
        r = self.robot
        covariances = []
        for alpha in (0.0, 0.06):
            r.reset(self.pose)
            self.assertEqual(r.last_wall_count, 0)
            self.assertFalse(r.pose_cov.any())
            # Use the same readings for both runs so only the assumed noise changes.
            with patch.object(self.world, 'read_encoders', return_value=(0.5, 0.7)), \
                    patch.object(self.world, 'cast_rays', return_value=[]):
                observe(self.world, r, self.pose, 0.5, 0.7, alpha, False)
            expected = ekf.predict_covariance(
                np.zeros((3, 3)), self.pose.theta, 0.5 * config.DT, 0.7 * config.DT, alpha
            )
            np.testing.assert_allclose(r.pose_cov, expected, rtol=1e-12)
            covariances.append(r.pose_cov.copy())
        self.assertGreater(np.trace(covariances[1]), np.trace(covariances[0]))

    def test_covariance_stays_symmetric_positive_and_bounded_on_seed_42(self):
        w = TrueWorld(seed=42)
        pose = w.get_start_pose()
        r = Robot(pose, w.goal_cell, w.get_known_walls())
        for _ in range(1500):
            pose, _, _, hit, _ = advance(w, r, pose, 0.06, True)
            self.assertFalse(hit)
            self.assertLess(np.max(np.abs(r.pose_cov - r.pose_cov.T)), 1e-12)
            self.assertGreaterEqual(np.linalg.eigvalsh(r.pose_cov).min(), -1e-12)
            self.assertLess(math.hypot(r.est_pose.x - pose.x, r.est_pose.y - pose.y), 0.04)
            if r.status == "GOAL_REACHED":
                break
        self.assertEqual(r.status, "GOAL_REACHED")
        self.assertLess(math.dist((pose.x, pose.y), w.goal_xy), config.GOAL_TOLERANCE)


if __name__ == "__main__":
    unittest.main()
