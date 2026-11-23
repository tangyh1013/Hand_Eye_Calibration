"""Verify the exported local simulation plan and its saved corner observations.

Run with the SDK Python environment. This never connects to robot hardware.
"""

import json
import math
from pathlib import Path
import cv2
import mujoco
import numpy as np
from calibration_motion import CalibrationMotion
from view_calibration_setup import build_scene, URDF, POSE_CONFIG

root = Path(__file__).resolve().parent
_, m, d = build_scene(movable_arms=True)
motion = CalibrationMotion(
    root / "artifacts/calibration_motion/trajectory.json", m, URDF, POSE_CONFIG
)
fixed = [m.body(name).id for name in ("base_link", "body_face", "calibration_board")]
fixed_pos = d.xpos[fixed].copy()
fixed_rot = d.xmat[fixed].copy()
baseline = {tuple(sorted(c.geom)): float(c.dist) for c in d.contact}
count = 0
maxstep = 0.0
maxvel = 0.0
maxacc = 0.0
actual_counts = {}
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
        mujoco.mj_fwdPosition(m, d)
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
    for s in motion.segments:
        c = s["capture"]
        if s["side"] != side or c is None:
            continue
        image = cv2.imread(str(root / c["image_path"]))
        assert image is not None and image.shape == (480, 640, 3)
        ok, corners = cv2.findChessboardCornersSB(
            cv2.cvtColor(image, cv2.COLOR_BGR2GRAY),
            (11, 8),
            cv2.CALIB_CB_NORMALIZE_IMAGE,
        )
        assert ok and len(corners) == 88
        counts[c["use"]] += 1
        if c["use"] == "fit":
            cv2.fillConvexPoly(
                mask, cv2.convexHull(corners.reshape(-1, 2).round().astype(np.int32)), 1
            )
    expected = motion.plan["statistics"][side]
    assert counts == {"fit": 48, "validation": 6}
    assert abs(float(mask.mean()) - expected["fit_corner_hull_union_fraction"]) < 1e-12
    assert mask.mean() > 0.85
    actual_counts[side] = {
        "images": counts,
        "all_88_corners_detected": True,
        "fit_corner_hull_union_fraction": float(mask.mean()),
    }
report = {
    "result": "pass",
    "sampled_configurations": count,
    "largest_joint_sample_step_rad": maxstep,
    "max_joint_velocity_rad_s": float(maxvel),
    "max_joint_acceleration_rad_s2": float(maxacc),
    "fixed_base_waist_board": True,
    "inactive_arm_fixed": True,
    "no_new_mesh_penetration": True,
    "baseline_overlap_increase_below_0_5_mm": True,
    "capture_validation": actual_counts,
    "simulation_only": True,
}
(root / "artifacts/calibration_motion/validation_report.json").write_text(
    json.dumps(report, indent=2) + "\n"
)
print(json.dumps(report, indent=2))
