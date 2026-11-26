from types import SimpleNamespace

import numpy as np
import pytest

from real.common.motion import ARM_NAMES, GripperKinematics
from real.Head_calibration.capture_data import (
    CAMERA_IDS,
    RobotHistory,
    select_pair,
    torso_wrist_transform,
)


def test_pair_uses_first_frame_after_one_second_and_rejects_missing_or_skewed():
    frames = {
        name: [{"exposure_monotonic_ns_estimate": t} for t in (990, 1010, 1020)]
        for name in CAMERA_IDS
    }
    pair = select_pair(frames, 1000, 2000)
    assert all(f["exposure_monotonic_ns_estimate"] == 1010 for f in pair.values())
    frames[CAMERA_IDS[1]] = []
    with pytest.raises(RuntimeError, match="no exposure"):
        select_pair(frames, 1000, 2000)
    frames[CAMERA_IDS[1]] = [{"exposure_monotonic_ns_estimate": 30_001_000}]
    with pytest.raises(RuntimeError, match="skew"):
        select_pair(frames, 1000, 100_001_000)


def test_feedback_is_paired_at_exposure_and_missing_brackets_fail():
    history = RobotHistory()
    for t, q in [(1_000_000_000, 0.01), (1_010_000_000, 0.03)]:
        states = {
            g: SimpleNamespace(
                position=np.full(7, q),
                velocity=np.zeros(7),
                torque=np.zeros(7),
                published_monotonic_ns=t,
                tick=1,
                sample_tick=1,
            )
            for g in ("left_arm", "right_arm")
        }
        history.observe(states)
    matched = history.match(1_005_000_000)
    np.testing.assert_allclose(matched["observed_q_rad"], np.full(14, 0.02))
    assert matched["feedback_pairing"]["right_arm"]["bracket_gap_ns"] == 10_000_000
    with pytest.raises(RuntimeError, match="outside"):
        history.match(2_000_000_000)
    history.lock.acquire()
    try:
        history.observe(states)
    finally:
        history.lock.release()
    assert history.skipped == 1


def test_torso_pose_is_independent_of_waist_angles():
    from sim.common.robot_model import URDF

    fk = GripperKinematics(URDF)
    q = np.linspace(-0.15, 0.15, 14)
    expected = torso_wrist_transform(fk, q)
    positions = dict(zip(ARM_NAMES, q))
    positions.update(
        waist_joint1=0.4, waist_joint2=-0.7, waist_joint3=0.2, body_face_joint=0.1
    )
    actual = np.linalg.solve(
        fk.transform("body_face", positions), fk.transform("r_wrist", positions)
    )
    np.testing.assert_allclose(actual, expected, atol=1e-12)


def test_saved_dataset_pairs_each_eye_to_feedback_without_waist(tmp_path):
    import json
    from sim.common.robot_model import URDF
    from real.common.motion import digest
    from real.Head_calibration.capture_dataset import HeadCaptureSession

    times = {CAMERA_IDS[0]: 2_004_000_000, CAMERA_IDS[1]: 2_006_000_000}

    class Cameras:
        ready = {"test": True}

        def check_health(self):
            pass

        def capture(self, capture_id, target_ns, end_ns):
            assert capture_id == "001_fit" and target_ns == 2_000_000_000
            assert end_ns == 3_000_000_000
            return {
                "images": {
                    c: {
                        "image": f"images/{c}/{capture_id}.png",
                        "exposure_monotonic_ns_estimate": times[c],
                    }
                    for c in CAMERA_IDS
                },
                "camera_stats": {},
            }

    plan = SimpleNamespace(
        urdf_path=URDF,
        fingerprints={"urdf": digest(URDF)},
        segments=[SimpleNamespace(capture={"id": "001"})],
        capture_position_tolerance=0.03,
        calibration_task="head_extrinsic_only",
    )
    session = HeadCaptureSession(tmp_path, plan, Cameras())
    for t, q in ((2_000_000_000, 0.001), (2_010_000_000, 0.002)):
        states = {
            g: SimpleNamespace(
                position=np.full(7, q),
                velocity=np.zeros(7),
                torque=np.zeros(7),
                published_monotonic_ns=t,
                tick=1,
                sample_tick=1,
            )
            for g in ("left_arm", "right_arm")
        }
        session.observe(states)
    event = {
        "id": "001",
        "use": "fit",
        "desired_arm_q_rad": [0.0] * 14,
        "stable_window_monotonic_ns_estimate": [1_000_000_000, 3_000_000_000],
    }
    session.capture(event)
    session.finish(completed=True)
    manifest = json.loads((tmp_path / "dataset_manifest.json").read_text())
    assert manifest["completed"] and not manifest["waist_motor_data_recorded"]
    assert manifest["calibration_task"] == "head_extrinsic_only"
    assert manifest["camera_intrinsics"] is None
    assert manifest["extrinsic_solution"] is None
    assert not manifest["solve_during_capture"]
    sample = json.loads((tmp_path / event["sample"]).read_text())
    assert sample["pair_exposure_skew_ns"] == 2_000_000
    for camera, expected in ((CAMERA_IDS[0], 0.0014), (CAMERA_IDS[1], 0.0016)):
        obs = sample["cameras"][camera]
        np.testing.assert_allclose(obs["observed_q_rad"], np.full(14, expected))
        assert all("waist" not in name for name in obs["joint_names"])
        assert np.shape(obs["T_body_face_r_wrist"]) == (4, 4)
    assert "waist" not in json.dumps(sample)
