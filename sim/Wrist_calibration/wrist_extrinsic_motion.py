"""Native wrist observations for later fixed-intrinsic eye-in-hand calibration."""

from pathlib import Path

import mujoco
import numpy as np

from sim.Wrist_calibration.camera_geometry import require_board_facing
from sim.Wrist_calibration.plan_calibration_motion import SceneChecks
from sim.Wrist_calibration.view_calibration_setup import (
    BOARD_CENTER, BOARD_ROTATION, build_scene as original_scene,
)
from sim.Wrist_calibration.wrist_camera_preview import camera_pose, project_points

ROOT = Path(__file__).resolve().parent
OUTPUT_ROOT = ROOT.parents[1] / "output/sim/Wrist_calibration"
DEFAULT_TRAJECTORY = OUTPUT_ROOT / "artifacts/wrist_extrinsic_20261126/trajectory.json"
WIDTH, HEIGHT = 1632, 1264
RIGHT_J6_UPPER_RAD = float(np.deg2rad(22))
RULES = {
    "image_size": [WIDTH, HEIGHT],
    "minimum_corner_spacing_px": 18.0,
    "maximum_incidence_deg": 45.0,
    "maximum_board_center_off_axis_deg": 35.0,
    "inner_corner_image_margin_fraction": 0.12,
    "plate_border_margin_px": 32.0,
    "right_j6_upper_deg": 22.0,
    "joint_limit_margin_rad": 0.04,
    "capture_dwell_s": 2.0,
    "select_frame_after_stable_s": 1.0,
}


def build_scene(board_center=BOARD_CENTER):
    spec, _, _ = original_scene(movable_arms=True, board_center=board_center)
    spec.visual.global_.offwidth = max(1632, spec.visual.global_.offwidth)
    spec.visual.global_.offheight = max(1632, spec.visual.global_.offheight)
    model = spec.compile()
    data = mujoco.MjData(model)
    mujoco.mj_forward(model, data)
    return spec, model, data


def transform(data, name):
    body = data.body(name)
    result = np.eye(4)
    result[:3, :3] = body.xmat.reshape(3, 3)
    result[:3, 3] = body.xpos
    return result


class WristExtrinsicChecks(SceneChecks):
    def __init__(self, model, data):
        super().__init__(model, data)
        self.lo = model.jnt_range[:, 0] + RULES["joint_limit_margin_rad"]
        self.hi = model.jnt_range[:, 1] - RULES["joint_limit_margin_rad"]
        self.hi[model.joint("arm_j6_r").qposadr[0]] = RIGHT_J6_UPPER_RAD

    def within_limits(self, q):
        q = np.asarray(q)
        return q.shape == (14,) and np.isfinite(q).all() and np.all(q >= self.lo) and np.all(q <= self.hi)

    def pose(self, q):
        return self.within_limits(q) and super().pose(q)

    def capture(self, q, side, full=True):
        if side not in ("left", "right") or not self.within_limits(q):
            return None
        inactive = slice(7, 14) if side == "left" else slice(0, 7)
        if np.any(np.asarray(q)[inactive] != 0):
            return None
        self.data.qpos[:] = q
        mujoco.mj_kinematics(self.model, self.data)
        # Moving wrist cameras need their world poses refreshed after FK.
        mujoco.mj_camlight(self.model, self.data)
        position, rotation = camera_pose(self.data, side)
        try:
            metrics = require_board_facing(position, rotation, self.center)
        except ValueError:
            return None
        cosine = abs((position - self.center) @ BOARD_ROTATION[:, 2]) / np.linalg.norm(position - self.center)
        incidence = float(np.rad2deg(np.arccos(np.clip(cosine, -1, 1))))
        corners = project_points(self.corners, position, rotation, WIDTH, HEIGHT)
        outline = project_points(self.outline, position, rotation, WIDTH, HEIGHT)
        margin = np.array([WIDTH, HEIGHT]) * RULES["inner_corner_image_margin_fraction"]
        grid = corners.reshape(8, 11, 2)
        spacing = min(np.linalg.norm(np.diff(grid, axis=0), axis=2).min(), np.linalg.norm(np.diff(grid, axis=1), axis=2).min())
        if (
            incidence > RULES["maximum_incidence_deg"]
            or metrics["board_center_off_axis_deg"] > RULES["maximum_board_center_off_axis_deg"]
            or spacing < RULES["minimum_corner_spacing_px"]
            or np.any(corners < margin) or np.any(corners > [WIDTH, HEIGHT] - margin)
            or np.any(outline < RULES["plate_border_margin_px"])
            or np.any(outline > np.array([WIDTH, HEIGHT]) - RULES["plate_border_margin_px"])
        ):
            return None
        if full and (not self.pose(q) or not self.unobstructed(position, self.corners)):
            return None
        return {"q": np.asarray(q).copy(), "position": position, "rotation": rotation,
                "corners": corners, "min_spacing": float(spacing),
                "metrics": {**metrics, "board_incidence_deg": incidence}}
