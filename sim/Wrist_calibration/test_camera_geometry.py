"""Regression checks for rigid cameras and physically board-facing motion."""

from pathlib import Path
import sys

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

import unittest

import mujoco
import numpy as np

from sim.Wrist_calibration.camera_geometry import (
    OPTICAL_TO_HOUSING,
    LENS_POSITION,
    require_board_facing,
    validate_manifest,
)
from sim.Wrist_calibration.view_calibration_setup import build_scene, BOARD_CENTER
from sim.Wrist_calibration.wrist_camera_preview import camera_pose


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

    def test_near_board_pose_is_rejected_even_when_optical_axis_is_aligned(self):
        from sim.Wrist_calibration.view_calibration_setup import BOARD_ROTATION

        with self.assertRaisesRegex(ValueError, "not facing"):
            require_board_facing(np.array([-0.3, 0, 0]), BOARD_ROTATION, np.zeros(3))
        require_board_facing(np.array([-0.7, 0, 0]), BOARD_ROTATION, np.zeros(3))

    def test_legacy_plan_cannot_silently_use_new_optics(self):
        with self.assertRaisesRegex(ValueError, "Obsolete"):
            validate_manifest({"format": "sw1_wrist_calibration_preview_v1"})

    def test_board_and_supports_move_together(self):
        center = np.array([1.0, 0.04, 0.9])
        _, model, data = build_scene(movable_arms=True, board_center=center)
        np.testing.assert_allclose(data.body("calibration_board").xpos, center)
        for side, offset in (("left", 0.3), ("right", -0.3)):
            support = data.geom(f"board_support_{side}")
            np.testing.assert_allclose(support.xpos, [1.07, 0.04 + offset, 0.41])
            self.assertAlmostEqual(
                float(model.geom(f"board_support_{side}").size[2]), 0.41
            )
        # Changing the board must not change the fixed pose2 robot or camera mounting.
        d0 = mujoco.MjData(self.model)
        mujoco.mj_forward(self.model, d0)
        for side in ("left", "right"):
            np.testing.assert_allclose(
                camera_pose(data, side)[0], camera_pose(d0, side)[0]
            )

    def test_board_clearance_bound_contains_every_robot_mesh_vertex(self):
        from sim.Wrist_calibration.plan_calibration_motion import SceneChecks

        _, model, data = build_scene(movable_arms=True, board_center=[1.0, 0, 0.82])
        checks = SceneChecks(model, data)
        max_x = -np.inf
        for g in checks.robot_geoms:
            mesh = model.geom_dataid[g]
            start = model.mesh_vertadr[mesh]
            vertices = model.mesh_vert[start : start + model.mesh_vertnum[mesh]]
            points = vertices @ data.geom_xmat[g].reshape(3, 3).T + data.geom_xpos[g]
            max_x = max(max_x, points[:, 0].max())
        actual_plane_separation = 1.0 - max_x - 0.0002
        self.assertGreater(checks.board_clearance(), 0.02)
        self.assertLessEqual(checks.board_clearance(), actual_plane_separation + 1e-7)

    def test_fisheye_boundary_can_clip_while_all_four_vertices_fit(self):
        from sim.Wrist_calibration.plan_calibration_motion import board_outline
        from sim.Wrist_calibration.view_calibration_setup import BOARD_ROTATION
        from sim.Wrist_calibration.wrist_camera_preview import project_points

        pixels = project_points(
            board_outline(np.zeros(3)), np.array([-0.14, 0, 0]), BOARD_ROTATION
        )
        vertices = pixels[::32]
        self.assertTrue(np.all(vertices >= [0, 0]) and np.all(vertices <= [639, 479]))
        self.assertFalse(np.all(pixels >= [0, 0]) and np.all(pixels <= [639, 479]))


if __name__ == "__main__":
    unittest.main()
