"""Verify the exported local simulation plan and its saved corner observations.

Run with the SDK Python environment. This never connects to robot hardware.
"""

import json
import math
import hashlib
import argparse
from pathlib import Path
import cv2
import mujoco
import numpy as np
from scipy.spatial.distance import cdist
from sim.Wrist_calibration.calibration_motion import CalibrationMotion
from sim.Wrist_calibration.camera_geometry import require_board_facing
from sim.Wrist_calibration.plan_calibration_motion import board_corners, SceneChecks, project
from sim.Wrist_calibration.view_calibration_setup import build_scene, URDF, POSE_CONFIG
from sim.Wrist_calibration.wrist_camera_preview import camera_pose
from sim.Wrist_calibration.coverage_metrics import coverage_report, TARGET

root = Path(__file__).resolve().parents[2] / "output/sim/Wrist_calibration"
parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument(
    "--plan", type=Path, default=root / "artifacts/calibration_motion/trajectory.json"
)
args = parser.parse_args()
board_center = np.array(json.loads(args.plan.read_text())["board"]["center_base_m"])
corners_world = board_corners(board_center)
_, m, d = build_scene(movable_arms=True, board_center=board_center)
motion = CalibrationMotion(args.plan, m, URDF, POSE_CONFIG)
fixed = [m.body(name).id for name in ("base_link", "body_face", "calibration_board")]
fixed_pos = d.xpos[fixed].copy()
fixed_rot = d.xmat[fixed].copy()
baseline = {tuple(sorted(c.geom)): float(c.dist) for c in d.contact}
checks = SceneChecks(m, d)
count = 0
maxstep = 0.0
maxvel = 0.0
maxacc = 0.0
minimum_board_clearance = float("inf")
actual_counts = {}
view_samples = {side: [] for side in ("left", "right")}
for i, s in enumerate(motion.segments):
    delta = motion.targets[i] - motion.origins[i]
    maxvel = max(maxvel, 1.875 * abs(delta).max() / s["move_s"])
    maxacc = max(maxacc, 10 / math.sqrt(3) * abs(delta).max() / s["move_s"] ** 2)
    n = max(3, int(np.ceil(1.875 * abs(delta).max() / 0.015)) + 1)
    last = None
    for t in np.linspace(motion.starts[i], motion.starts[i] + s["move_s"], n):
        q, status = motion.sample(t)
        if last is not None:
            maxstep = max(maxstep, float(abs(q - last).max()))
        last = q
        inactive = "_r" if s["side"] == "left" else "_l"
        for j in range(m.njnt):
            if m.joint(j).name.endswith(inactive):
                assert abs(q[j]) < 1e-12
        d.qpos[:] = q
        assert checks.pose(q), (i, t, "view direction, board visibility or collision")
        minimum_board_clearance = min(minimum_board_clearance, checks.board_clearance())
        for side in view_samples:
            view_samples[side].append(
                require_board_facing(*camera_pose(d, side), board_center)
            )
        np.testing.assert_allclose(d.xpos[fixed], fixed_pos, atol=1e-12)
        np.testing.assert_allclose(d.xmat[fixed], fixed_rot, atol=1e-12)
        for c in d.contact:
            key = tuple(sorted(c.geom))
            allowed = baseline[key] - 0.0005 if key in baseline else -1e-5
            assert c.dist >= allowed, (i, t, c.geom, c.dist, allowed)
        count += 1
    np.testing.assert_allclose(last, motion.targets[i], atol=1e-10)
    q, _ = motion.sample(motion.starts[i] + s["move_s"] + s["hold_s"] / 2)
    np.testing.assert_allclose(q, motion.targets[i], atol=1e-10)
np.testing.assert_allclose(motion.sample(0)[0], np.zeros(14), atol=1e-12)
np.testing.assert_allclose(
    motion.sample(motion.duration + 1)[0], np.zeros(14), atol=1e-12
)
assert maxvel <= 0.35 + 1e-10 and maxacc <= 0.6 + 1e-10
for side in ("left", "right"):
    mask = np.zeros((480, 640), np.uint8)
    counts = {"fit": 0, "validation": 0}
    board_fractions = []
    for s in motion.segments:
        c = s["capture"]
        if s["side"] != side or c is None:
            continue
        d.qpos[:] = s["target_qpos"]
        mujoco.mj_forward(m, d)
        position, rotation = camera_pose(d, side)
        np.testing.assert_allclose(
            position, np.array(c["T_base_optical_nominal"])[:3, 3], atol=1e-10
        )
        np.testing.assert_allclose(
            rotation, np.array(c["T_base_optical_nominal"])[:3, :3], atol=1e-10
        )
        image_path = root / c["image_path"]
        assert hashlib.sha256(image_path.read_bytes()).hexdigest() == c["image_sha256"]
        image = cv2.imread(str(image_path))
        assert image is not None and image.shape == (480, 640, 3)
        ok, corners = cv2.findChessboardCornersSB(
            cv2.cvtColor(image, cv2.COLOR_BGR2GRAY),
            (11, 8),
            cv2.CALIB_CB_NORMALIZE_IMAGE,
        )
        assert ok and len(corners) == 88
        distances = cdist(
            project(corners_world, position, rotation), corners.reshape(-1, 2)
        )
        assert distances.min(axis=1).max() < 1.5
        assert len(set(distances.argmin(axis=1))) == 88
        if "board_mask_path" in c:
            mask_path = root / c["board_mask_path"]
            assert (
                hashlib.sha256(mask_path.read_bytes()).hexdigest()
                == c["board_mask_sha256"]
            )
            board_mask = cv2.imread(str(mask_path), cv2.IMREAD_GRAYSCALE)
            assert board_mask is not None and board_mask.shape == (480, 640)
            assert set(np.unique(board_mask)) <= {0, 255}
            fraction = float((board_mask > 0).mean())
            assert abs(fraction - c["board_pixel_fraction"]) < 1e-12
            assert fraction >= motion.plan["generation"]["min_board_pixel_fraction"]
            board_fractions.append(fraction)
        counts[c["use"]] += 1
        if c["use"] == "fit":
            cv2.fillConvexPoly(
                mask, cv2.convexHull(corners.reshape(-1, 2).round().astype(np.int32)), 1
            )
    expected = motion.plan["statistics"][side]
    assert counts == {
        "fit": expected["fit_count"],
        "validation": expected["validation_count"],
    }
    assert counts["fit"] >= 48 and counts["validation"] == 6
    assert abs(float(mask.mean()) - expected["fit_corner_hull_union_fraction"]) < 1e-12
    actual_counts[side] = {
        "images": counts,
        "all_88_corners_detected": True,
        "fit_corner_hull_union_fraction": float(mask.mean()),
        "single_frame_board_pixel_fraction_range": [
            min(board_fractions),
            max(board_fractions),
        ]
        if board_fractions
        else None,
    }
coverage = coverage_report(motion.plan)
for side, result in coverage["sides"].items():
    assert result["fit_union_fraction"] >= TARGET, (
        side,
        "cumulative coverage below target",
    )
    expected = motion.plan["statistics"][side]
    assert (
        abs(result["fit_union_fraction"] - expected["fit_board_mask_union_fraction"])
        < 1e-12
    )
    actual_counts[side]["fit_board_mask_union_fraction"] = result["fit_union_fraction"]
report = {
    "result": "pass",
    "source_plan_sha256": hashlib.sha256(args.plan.read_bytes()).hexdigest(),
    "sampled_configurations": count,
    "largest_joint_sample_step_rad": maxstep,
    "max_joint_velocity_rad_s": float(maxvel),
    "max_joint_acceleration_rad_s2": float(maxacc),
    "fixed_base_waist_board": True,
    "inactive_arm_fixed": True,
    "no_new_mesh_penetration": True,
    "baseline_overlap_increase_below_0_5_mm": True,
    "capture_validation": actual_counts,
    "geometry_revision": motion.plan["geometry_revision"],
    "camera_view_validation": {
        side: {
            "max_board_center_off_axis_deg": max(
                v["board_center_off_axis_deg"] for v in values
            ),
            "optical_elevation_deg_range": [
                min(v["optical_elevation_deg"] for v in values),
                max(v["optical_elevation_deg"] for v in values),
            ],
            "max_abs_image_roll_deg": max(abs(v["image_roll_deg"]) for v in values),
            "camera_to_board_center_m_range": [
                min(v["camera_to_board_center_m"] for v in values),
                max(v["camera_to_board_center_m"] for v in values),
            ],
            "outer_board_visible_throughout_sampled_path": True,
        }
        for side, values in view_samples.items()
    },
    "simulation_only": True,
    "board_center_base_m": board_center.tolist(),
    "robot_board_clearance_at_least_m": 0.02,
    "sampled_minimum_robot_board_clearance_lower_bound_m": minimum_board_clearance,
}
(args.plan.parent / "validation_report.json").write_text(
    json.dumps(report, indent=2) + "\n"
)
print(json.dumps(report, indent=2))
