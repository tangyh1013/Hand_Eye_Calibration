"""Numerical recovery, transform direction and data-integrity regressions."""

import unittest
import numpy as np

from dataset import board_points, rigid_transform
from geometry import from_vector, inverse
from hand_eye import solve_hand_eye, refine_hand_eye
from intrinsics import Camera, calibrate_intrinsics, radial_validation


class CalibrationTests(unittest.TestCase):
    def setUp(self):
        self.points = board_points((11, 8), 0.06)
        self.K = np.array([[260.0, 0, 319.5], [0, 250.0, 239.5], [0, 0, 1.0]])

    def test_exact_hand_eye_recovery_and_transform_direction(self):
        rng = np.random.default_rng(42)
        X = from_vector([0.2, -0.3, 0.1, 0.04, 0.02, 0.05])
        B = from_vector([0.1, 0.1, -0.2, 1, 0, 0.7])
        grippers = [
            from_vector(np.r_[rng.normal(0, 0.5, 3), rng.normal(0, 0.2, 3)])
            for _ in range(15)
        ]
        cameras = [inverse(g @ X) @ B for g in grippers]
        fitted, _ = solve_hand_eye(grippers, cameras)
        np.testing.assert_allclose(fitted, X, atol=1e-10)
        for g, c in zip(grippers, cameras):
            np.testing.assert_allclose(g @ fitted @ c, B, atol=1e-10)

    def test_one_axis_and_stationary_motion_are_rejected(self):
        for vectors in (
            [np.zeros(6)] * 5,
            [[0, 0, a, 0, 0, 0] for a in np.linspace(0, 0.8, 5)],
        ):
            grippers = [from_vector(v) for v in vectors]
            with self.assertRaisesRegex(ValueError, "Degenerate"):
                solve_hand_eye(grippers, [inverse(g) for g in grippers])

    def test_intrinsics_and_pnp_recover_both_camera_models(self):
        rng = np.random.default_rng(7)
        poses = [
            from_vector(
                np.r_[
                    rng.uniform(-0.5, 0.5, 3),
                    rng.uniform(-0.15, 0.15, 2),
                    rng.uniform(0.65, 1.0),
                ]
            )
            for _ in range(12)
        ]
        for model, D in (
            ("fisheye", [0.04, -0.002, 0.0005, 0]),
            ("pinhole", [-0.04, 0.01, 0.001, -0.001, 0]),
        ):
            with self.subTest(model=model):
                camera = Camera(model, self.K, np.array(D), (640, 480))
                pixels = [camera.project(self.points, T) for T in poses]
                fitted, _, rms = calibrate_intrinsics(
                    self.points, pixels, (640, 480), model
                )
                self.assertLess(rms, 0.001)
                np.testing.assert_allclose(fitted.K, self.K, atol=0.005)
                estimate = fitted.solve_board_pose(self.points, pixels[-1])
                np.testing.assert_allclose(estimate, poses[-1], atol=1e-4)
                radial_validation(fitted, self.points, poses)

    def test_invalid_transform_and_nonmonotonic_lens_rejected(self):
        for bad in (np.zeros((4, 4)), np.diag([2, 1, 1, 1]), np.full((4, 4), np.nan)):
            with self.assertRaises(ValueError):
                rigid_transform(bad)
        camera = Camera("fisheye", self.K, np.array([-2.0, 0, 0, 0]), (640, 480))
        with self.assertRaisesRegex(ValueError, "Non-monotonic"):
            radial_validation(camera, self.points, [from_vector([0, 0, 0, 0, 0, 0.3])])

    def test_joint_hand_eye_pixel_refinement_without_truth_inputs(self):
        rng = np.random.default_rng(21)
        camera = Camera("fisheye", self.K, np.array([0.04, 0, 0, 0]), (640, 480))
        X = from_vector([0.3, -0.2, 0.1, 0.04, -0.02, 0.06])
        B = from_vector([0.1, 0, 0.2, 1.0, 0, 0.8])
        poses = [
            from_vector(
                np.r_[
                    rng.uniform(-0.5, 0.5, 3),
                    rng.uniform(-0.2, 0.2, 2),
                    rng.uniform(0.7, 1.0),
                ]
            )
            for _ in range(12)
        ]
        grippers = [B @ inverse(c) @ inverse(X) for c in poses]
        pixels = [camera.project(self.points, c) for c in poses]
        estimate, board, _ = refine_hand_eye(
            camera, self.points, grippers, pixels, poses
        )
        np.testing.assert_allclose(estimate, X, atol=1e-8)
        np.testing.assert_allclose(board, B, atol=1e-8)


if __name__ == "__main__":
    unittest.main()
