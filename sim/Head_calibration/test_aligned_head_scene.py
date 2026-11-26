import json
from copy import deepcopy

import mujoco
import numpy as np
import pytest

from sim.Head_calibration.aligned_head_scene import (
    read_profile,
    build_scene,
    CameraProjection,
    AlignedChecks,
)
from sim.Head_calibration.head_camera_scene import build_scene as nominal_scene
from sim.Head_calibration.head_camera_site_limits import DEFAULT_TRAJECTORY


def test_empirical_projection_roundtrip_each_eye_and_native_scaling():
    profile = read_profile()
    for eye in ("left", "right"):
        small = CameraProjection(profile, eye, 408, 316)
        full = CameraProjection(profile, eye)
        rays = small.rays()[::17, ::19]
        x, y = np.meshgrid(np.arange(0, 408, 19), np.arange(0, 316, 17))
        expected = np.stack([x, y], axis=-1)
        np.testing.assert_allclose(
            small.project(rays, np.zeros(3), np.eye(3)), expected, atol=1e-8
        )
        np.testing.assert_allclose(
            full.project(rays, np.zeros(3), np.eye(3)),
            (expected + 0.5) * 4 - 0.5,
            atol=1e-8,
        )


def test_alignment_keeps_collision_geometry_and_rejects_real_clipped_stop():
    profile = read_profile()
    _, original, baseline = nominal_scene()
    _, model, data = build_scene(profile)
    np.testing.assert_array_equal(model.geom_contype, original.geom_contype)
    np.testing.assert_array_equal(model.geom_conaffinity, original.geom_conaffinity)
    checks = AlignedChecks(model, data, profile)
    assert checks.collision_free(np.zeros(7))
    assert checks.hi[5] == np.deg2rad(22)
    plan = json.loads(DEFAULT_TRAJECTORY.read_text())
    clipped = next(c for c in plan["captures"] if c["id"] == "028")
    assert checks.capture(np.array(clipped["qpos"]), full=False) is None
    valid = next(c for c in plan["captures"] if c["id"] == "004")
    assert checks.capture(np.array(valid["qpos"])) is not None
    head_ids = [
        i
        for i in range(model.ngeom)
        if model.body(model.geom_bodyid[i]).name == "body_face"
    ]
    assert head_ids and all(model.geom_contype[i] == 1 for i in head_ids)
    assert all(model.geom_group[i] == 5 for i in head_ids)


def test_joint_alignment_recovers_known_model_and_uses_holdout_only_for_validation():
    from Offline_calibration.head_sim_alignment import (
        fit_alignment,
        predict_observation,
    )

    truth = read_profile()
    _, model, data = nominal_scene()
    source = json.loads(DEFAULT_TRAJECTORY.read_text())
    rows = []
    for i, capture in enumerate(source["captures"][::2][:40]):
        data.qpos[:] = capture["qpos"]
        mujoco.mj_forward(model, data)
        body, wrist = data.body("body_face"), data.body("r_wrist")
        Tb, Tw = np.eye(4), np.eye(4)
        for T, b in ((Tb, body), (Tw, wrist)):
            T[:3, :3], T[:3, 3] = b.xmat.reshape(3, 3), b.xpos
        for eye in ("left", "right"):
            row = {
                "id": capture["id"],
                "eye": eye,
                "detected": True,
                "use": "fit" if i < 32 else "validation",
                "T_body_face_r_wrist": np.linalg.solve(Tb, Tw).tolist(),
                "nominal_corners_px": capture["views"][eye]["detection"][
                    "detected_corners_px"
                ],
            }
            row["corners_xy_px"] = predict_observation(row, truth).tolist()
            rows.append(row)
    evidence = {
        "source_dataset": "synthetic_regression",
        "source_files_sha256": {},
        "observations": rows,
    }
    fitted, report = fit_alignment(evidence)
    for eye in ("left", "right"):
        assert fitted["validation"][eye]["validation"]["after_rms_px"] < 1e-5
        np.testing.assert_allclose(
            fitted["cameras"][eye]["K"], truth["cameras"][eye]["K"], atol=1e-4
        )
    corrupted = deepcopy(evidence)
    for row in corrupted["observations"]:
        if row["use"] == "validation":
            row["corners_xy_px"] = (
                np.asarray(row["corners_xy_px"]) + [100, 0]
            ).tolist()
    with pytest.raises(RuntimeError, match="Held-out"):
        fit_alignment(corrupted)


def test_aligned_replay_checks_limits_dwell_and_evidence_integrity(tmp_path):
    from sim.Head_calibration.aligned_head_scene import AlignedMotion, profile_metadata
    from sim.Head_calibration.head_camera_motion import move_duration
    from sim.Head_calibration.head_camera_scene import JOINT_NAMES
    from sim.Head_calibration.head_camera_site_limits import SITE_CONSTRAINTS
    from sim.Head_calibration.plan_head_camera_motion import digest, scene_xml

    profile = read_profile()
    spec, model, data = build_scene(profile)
    (tmp_path / "scene.xml").write_text(scene_xml(spec))
    (tmp_path / "profile.json").write_text(json.dumps(profile))
    source = json.loads(DEFAULT_TRAJECTORY.read_text())
    q = np.array(next(c for c in source["captures"] if c["id"] == "004")["qpos"])
    seconds = move_duration(np.zeros(7), q)
    plan = {
        "format": "sw1_right_arm_head_calibration_aligned_v1",
        "simulation_only": True,
        "scene": "scene.xml",
        "scene_sha256": digest(tmp_path / "scene.xml"),
        "alignment_profile": "profile.json",
        "alignment_profile_sha256": digest(tmp_path / "profile.json"),
        "camera_assumptions": profile_metadata(profile),
        "joint_names": JOINT_NAMES,
        "site_constraints": SITE_CONSTRAINTS,
        "initial_qpos": [0.0] * 7,
        "total_duration_s": 2 * seconds + 2,
        "segments": [
            {
                "target_qpos": q.tolist(),
                "move_s": seconds,
                "hold_s": 2.0,
                "capture": {"id": "004"},
            },
            {
                "target_qpos": [0.0] * 7,
                "move_s": seconds,
                "hold_s": 0.0,
                "capture": None,
            },
        ],
    }
    path = tmp_path / "trajectory.json"
    path.write_text(json.dumps(plan))
    motion = AlignedMotion(path, model)
    for time in (seconds, seconds + 1, seconds + 2):
        np.testing.assert_allclose(motion.sample(time)[0], q, atol=1e-12)
    np.testing.assert_allclose(
        motion.sample(motion.duration)[0], np.zeros(7), atol=1e-12
    )
    unsafe = deepcopy(plan)
    unsafe["segments"][0]["target_qpos"][5] = np.deg2rad(23)
    path.write_text(json.dumps(unsafe))
    with pytest.raises(ValueError, match="Unsafe"):
        AlignedMotion(path, model)
    short_dwell = deepcopy(plan)
    short_dwell["segments"][0]["hold_s"] = 1.0
    path.write_text(json.dumps(short_dwell))
    with pytest.raises(ValueError, match="two second"):
        AlignedMotion(path, model)
    path.write_text(json.dumps(plan))
    (tmp_path / "profile.json").write_text(json.dumps({**profile, "changed": True}))
    with pytest.raises(ValueError, match="Verified alignment_profile changed"):
        AlignedMotion(path, model)


def test_native_detection_retry_retains_corner_error_gate(monkeypatch):
    import sim.Head_calibration.verify_head_camera_motion as verification

    image = np.full((1264, 1632, 3), 230, np.uint8)
    for row in range(9):
        for col in range(12):
            if (row + col) % 2 == 0:
                image[
                    300 + 20 * row : 320 + 20 * row, 400 + 20 * col : 420 + 20 * col
                ] = 10
    x, y = np.meshgrid(
        400 + 20 * np.arange(1, 12) - 0.5, 300 + 20 * np.arange(1, 9) - 0.5
    )
    expected = np.column_stack([x.ravel(), y.ravel()])
    monkeypatch.setattr(verification, "detect_target", lambda *args: None)
    detected, method = verification.recheck_native_target(image, expected)
    assert method == "normalized_accurate_roi"
    assert detected["count"] == 88 and detected["max_error_px"] < 1
    assert verification.recheck_native_target(image, expected + [30, 0])[0] is None
