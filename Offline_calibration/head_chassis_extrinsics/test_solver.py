"""Holdout isolation against independent URDF FK, without simulator truth input."""

import json
import numpy as np
import pytest

from real.Head_Chassis_calibration.front_plan import (
    CAMERAS,
    POINTS,
    WORLD_BOARD,
    base_pose,
    load_plan,
    transform_xyyaw,
)
from real.common.motion import GripperKinematics, WAIST_NAMES
from .solver import Problem
from .checkerboard import check_pixel_convention


def dataset(folder):
    plan = load_plan()
    fk = GripperKinematics(plan.urdf)
    K = np.array(plan.nominal["rectified_K"])
    frames = []
    for row in plan.rows:
        f = {**row, "cameras": {}}
        for n in CAMERAS:
            world_cam = (
                transform_xyyaw(base_pose(row["station"]))
                @ fk.transform(
                    plan.nominal["camera_parents"][n],
                    dict(zip(WAIST_NAMES, row["q_rad"])),
                )
                @ plan.nominal["cameras"][n]
            )
            camera_board = np.linalg.solve(world_cam, WORLD_BOARD)
            points = POINTS @ camera_board[:3, :3].T + camera_board[:3, 3]
            uv = points[:, :2] / points[:, 2:] * [K[0, 0], K[1, 1]] + K[:2, 2]
            f["cameras"][n] = dict(
                accepted=True, object_points=POINTS.tolist(), pixels=uv.tolist()
            )
        frames.append(f)
    (folder / "nominal.json").write_text(json.dumps(plan.nominal))
    (folder / "observations.json").write_text(
        json.dumps(dict(complete=True, frames=frames))
    )
    return frames


def test_correct_camera_frames_and_holdout_isolation(tmp_path):
    frames = dataset(tmp_path)
    first = Problem(tmp_path)
    zero = np.zeros(first.count)
    assert first.count == 98
    assert first.metrics(zero, "train")["rms_px"] < 1e-4
    assert first.metrics(zero, "validation")["rms_px"] < 1e-4
    for f in frames:
        f["wheel_odometry_xyyaw_estimate"] = [999, 999, 999]
        if f["split"] == "validation":
            for r in f["cameras"].values():
                r["pixels"] = (np.array(r["pixels"]) + [3, 0]).tolist()
    (tmp_path / "observations.json").write_text(
        json.dumps(dict(complete=True, frames=frames))
    )
    second = Problem(tmp_path)
    np.testing.assert_array_equal(first.board_initial, second.board_initial)
    np.testing.assert_array_equal(first.residual(zero), second.residual(zero))
    assert abs(second.metrics(zero, "validation")["rms_px"] - 3) < 1e-4


def test_incomplete_and_malformed_measurements_rejected(tmp_path):
    frames = dataset(tmp_path)
    (tmp_path / "observations.json").write_text(
        json.dumps(dict(complete=False, frames=frames))
    )
    with pytest.raises(ValueError, match="Incomplete"):
        Problem(tmp_path)
    frames[0]["q_rad"] = [0, 0, 0]
    (tmp_path / "observations.json").write_text(
        json.dumps(dict(complete=True, frames=frames))
    )
    with pytest.raises(ValueError, match="joint"):
        Problem(tmp_path)


def test_black_white_orientation_is_consistent_under_rotation():
    assert len(check_pixel_convention()) == 4
