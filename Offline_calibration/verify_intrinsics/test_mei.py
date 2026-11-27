"""CPU-only numerical checks; no SDK, camera, or robot connection."""

import unittest

import cv2
import numpy as np

from Offline_calibration.verify_intrinsics.mei import (
    MeiCamera, corner_holdout_mask, validate_view,
)


class MeiChecks(unittest.TestCase):
    def setUp(self):
        self.K = np.array([[1350., 0, 812.], [0, 1345., 630.], [0, 0, 1]])
        self.D = np.array([-.0098, .2451, .000985, -.00216])
        self.camera = MeiCamera(self.K, self.D, 1.5387, (1632, 1264))
        x, y = np.meshgrid(np.arange(11)*.006, np.arange(8)*.006)
        self.points = np.c_[x.ravel(), y.ravel(), np.zeros(88)]
        self.pose = np.array([.25, -.4, .2, .07, -.09, .34])

    def test_pinhole_limit_matches_independent_opencv_projection(self):
        camera = MeiCamera(self.K, self.D, 0., (1632, 1264))
        expected = cv2.projectPoints(self.points, self.pose[:3], self.pose[3:],
                                     self.K, self.D)[0].reshape(-1, 2)
        np.testing.assert_allclose(camera.project(self.points, self.pose), expected, atol=1e-10)

    def test_wide_angle_inverse_recovers_known_directions(self):
        angles = np.deg2rad([-78., -50., 0., 35., 76.])
        rays = np.c_[np.sin(angles), np.full(5, .1), np.cos(angles)]
        rays /= np.linalg.norm(rays, axis=1, keepdims=True)
        recovered = self.camera.rays(self.camera.project_rays(rays))
        np.testing.assert_allclose(recovered, rays, atol=1e-10)

    def test_fixed_intrinsics_recover_board_pose(self):
        pixels = self.camera.project(self.points, self.pose)
        result = validate_view(self.camera, self.points, pixels, (11, 8))
        np.testing.assert_allclose(result['pose_rvec_t_m'], self.pose, atol=1e-8)
        self.assertLess(result['rms_px'], 1e-8)
        self.assertLess(result['holdout_rms_px'], 1e-8)
        np.testing.assert_array_equal(self.camera.K, self.K)
        np.testing.assert_array_equal(self.camera.D, self.D)
        self.assertFalse(self.camera.K.flags.writeable)

    def test_heldout_pixels_do_not_leak_into_pose_estimate(self):
        pixels = self.camera.project(self.points, self.pose)
        pixels[~corner_holdout_mask((11, 8)), 0] += .75
        result = validate_view(self.camera, self.points, pixels, (11, 8))
        np.testing.assert_allclose(result['holdout_pose_rvec_t_m'], self.pose, atol=1e-8)
        self.assertAlmostEqual(result['holdout_rms_px'], .75, places=8)
        self.assertLess(result['rms_px'], result['holdout_rms_px'])

    def test_wrong_model_is_rejected(self):
        with self.assertRaisesRegex(ValueError, 'Wrong lens model'):
            MeiCamera.from_record({'model': 'fisheye', 'D_order': ['k1','k2','p1','p2']})
        intr = dict(zip(('k1','k2','p1','p2'), self.D))
        intr.update(k3=.01, k5=0, k6=0)
        with self.assertRaisesRegex(ValueError, 'reserved'):
            MeiCamera.from_record({'model':'mei', 'D_order':['k1','k2','p1','p2'],
                                   'frame':{'intrinsics':intr}})


if __name__ == '__main__':
    unittest.main()
