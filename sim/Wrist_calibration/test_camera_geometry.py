"""Regression checks for rigid cameras and physically board-facing motion."""

import unittest

import mujoco
import numpy as np

from camera_geometry import (
    OPTICAL_TO_HOUSING,
    LENS_POSITION,
    require_board_facing,
    validate_manifest,
)
from view_calibration_setup import build_scene, BOARD_CENTER
from wrist_camera_preview import camera_pose


class CameraGeometryTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        _, cls.model, _ = build_scene(movable_arms=True)

    def test_render_camera_is_rigidly_attached_for_arbitrary_joint_angles(self):
        d = mujoco.MjData(self.model)
        for q in (np.zeros(14), np.linspace(-0.2, 0.2, 14)):
            d.qpos[:] = q
            mujoco.mj_forward(self.model, d)
            for side, suffix in (("left", "l"), ("right", "r")):
                housing = d.body(f"wrist_camera_{suffix}_link")
                r = housing.xmat.reshape(3, 3)
                p, optical = camera_pose(d, side)
                np.testing.assert_allclose(
                    p, housing.xpos + r @ LENS_POSITION[side], atol=1e-12
                )
                np.testing.assert_allclose(optical, r @ OPTICAL_TO_HOUSING, atol=1e-12)
                # The blue axis in the whole-body viewer uses the identical transform.
                tip = d.site(f"{side}_optical_forward_tip").xpos
                np.testing.assert_allclose(tip - p, optical[:, 2] * 0.65, atol=1e-12)

    def test_old_downward_capture_is_rejected(self):
        d = mujoco.MjData(self.model)
        # First capture in the superseded coverage-only trajectory: optics point down.
        d.qpos[:7] = [
            -0.2209575872,
            0.2983036630,
            -0.7865422502,
            0.8302268808,
            -0.6616661768,
            -0.0936423470,
            0.1468816671,
        ]
        mujoco.mj_forward(self.model, d)
        with self.assertRaisesRegex(ValueError, "not facing"):
            require_board_facing(*camera_pose(d, "left"), BOARD_CENTER)

    def test_pose2_passes_for_both_wrists(self):
        d = mujoco.MjData(self.model)
        mujoco.mj_forward(self.model, d)
        for side in ("left", "right"):
            require_board_facing(*camera_pose(d, side), BOARD_CENTER)

    def test_legacy_plan_cannot_silently_use_new_optics(self):
        with self.assertRaisesRegex(ValueError, "Obsolete"):
            validate_manifest({"format": "sw1_wrist_calibration_preview_v1"})


if __name__ == "__main__":
    unittest.main()
