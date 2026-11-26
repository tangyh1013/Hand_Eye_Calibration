"""Native wrist timing, data contracts and the complete offline collection path."""
from dataclasses import replace
import json
from pathlib import Path
from types import SimpleNamespace

import cv2
import numpy as np
import pytest

from real.Wrist_calibration.camera_capture import WristFrameBuffer, CAMERA_IDS, WIDTH, HEIGHT
from real.Wrist_calibration.capture_dataset import WristCaptureSession
from real.Wrist_calibration.wrist_extrinsic_capture import main
from real.Wrist_calibration.wrist_extrinsic_plan import prepare_extrinsic_plan
from real.Wrist_calibration.coverage_report import generate_coverage
from real.common.motion import ARM_GROUP_NAMES, digest
from real.common.replay import SDK_ROOT, CaptureWriter, dry_run

HERE = Path(__file__).resolve().parent


@pytest.fixture(scope="module")
def plan():
    return prepare_extrinsic_plan(config_path=HERE / "robot_config.json", sdk_root=SDK_ROOT, speed=1)


def fake_clock(monkeypatch, now):
    import real.Wrist_calibration.camera_capture as module
    monkeypatch.setattr(module.time, "monotonic_ns", lambda: now[0])
    monkeypatch.setattr(module.time, "time_ns", lambda: now[0] + 98_000_000_000)


def test_native_low_rate_selection_keeps_sender_clock_unverified(monkeypatch):
    now = [2_000_000_000]
    fake_clock(monkeypatch, now)
    sink = WristFrameBuffer(CAMERA_IDS, [0, 0], 5)
    for i in range(6):
        now[0] += 200_000_000
        for camera in CAMERA_IDS:
            assert sink.put(camera, SimpleNamespace(width=WIDTH, height=HEIGHT, timestamp_us=10_000 + i * 200_000))
    frame = sink.select(("wrist_right",), 3_000_000_000, 4_000_000_000)["wrist_right"]
    assert frame["selection_monotonic_ns"] == 3_000_000_000
    assert frame["sdk_source_timestamp_us"] == 810_000
    assert frame["pose_pairing_basis"] == "receiver_arrival_proxy"
    assert frame["exposure_monotonic_ns_estimate"] is None
    assert frame["exposure_time_verified"] is False
    assert sink.stats()["wrist_left"]["observed_arrival_fps"] == pytest.approx(5)
    with pytest.raises(RuntimeError, match="no fresh frame"):
        sink.select(("wrist_right",), 4_000_000_000, 5_000_000_000)


def test_sender_clock_duplicates_bad_modes_and_known_mapping(monkeypatch):
    now = [2_000_000_000]
    fake_clock(monkeypatch, now)
    frame = SimpleNamespace(width=WIDTH, height=HEIGHT, timestamp_us=99_990_000)
    sink = WristFrameBuffer((CAMERA_IDS[0],), [0], 10, source_clock="realtime")
    assert sink.put(CAMERA_IDS[0], frame)
    assert not sink.put(CAMERA_IDS[0], frame)
    selected = sink.snapshot()[CAMERA_IDS[0]][0]
    assert selected["mapped_source_monotonic_ns"] == 1_990_000_000
    assert selected["exposure_time_verified"] is False
    assert selected["pose_pairing_basis"] == "mapped_sender_timestamp"
    for width, ts in ((640, 99_990_000), (WIDTH, 0), (WIDTH, 90_000_000)):
        rejected = WristFrameBuffer((CAMERA_IDS[0],), [0], 10, source_clock="realtime")
        assert not rejected.put(CAMERA_IDS[0], SimpleNamespace(width=width, height=HEIGHT, timestamp_us=ts))
        with pytest.raises(RuntimeError, match="ingest failed"):
            rejected.snapshot()
    frame.timestamp_us -= 1
    assert not sink.put(CAMERA_IDS[0], frame)
    assert "regressed" in str(sink.error)


def test_faster_than_requested_stream_retains_the_stable_capture_time(monkeypatch):
    now = [1_000_000_000]
    fake_clock(monkeypatch, now)
    sink = WristFrameBuffer(("wrist_right",), [0], 10)
    for i in range(240):
        now[0] = 1_000_000_000 + round(i * 1e9 / 60)
        assert sink.put("wrist_right", SimpleNamespace(width=WIDTH, height=HEIGHT, timestamp_us=now[0] // 1000))
    # Request handled at stable end + 0.2 s; desired image was 1.2 s ago.
    end = now[0] - 200_000_000
    target = end - 1_000_000_000
    image = sink.select(("wrist_right",), target, end)["wrist_right"]
    assert 0 <= image["selection_monotonic_ns"] - target < 17_000_000


def test_offline_replay_uses_arm_only_body_face_and_site_limit(plan, tmp_path):
    assert plan.record_raw_telemetry is False
    assert plan.capture_reference_frame == "body_face"
    assert plan.capture_position_tolerance == .03
    assert plan.upper[12] == pytest.approx(np.deg2rad(22))
    assert list(plan.groups) == ["left_arm", "right_arm"]
    assert sum(s.capture is not None for s in plan.segments) == 96
    writer = CaptureWriter(tmp_path, plan, quiet=True)
    try:
        assert dry_run(plan, writer)["completed"]
    finally:
        writer.close()
    events = [json.loads(line) for line in (tmp_path / "capture_events.jsonl").read_text().splitlines()]
    assert len(events) == 96
    for event in events:
        assert event["reference_frame"] == "body_face"
        assert set(event["observed"]) == set(ARM_GROUP_NAMES)
        assert "T_base_gripper_assuming_locked_waist" not in event
        assert "assumed_fixed_waist_pose2_rad" not in event
    for side in ("left", "right"):
        assert sum(e["id"].startswith(side) and e["use"] == "fit" for e in events) == 40


def test_dataset_saves_one_active_frame_and_measured_feedback(plan, tmp_path, monkeypatch):
    from real.common.capture_feedback import relative_gripper_transform
    import real.common.capture_feedback as feedback_module
    q = next(s.target for s in plan.segments if s.capture)
    selected_ns = 2_100_000_000
    calls = []

    def capture(capture_id, target, end, ids):
        calls.append((capture_id, target, end, ids))
        return {"images": {ids[0]: {"image": "images/test.png", "sha256": "test-only",
                 "selection_monotonic_ns": selected_ns, "pose_pairing_basis": "receiver_arrival_proxy",
                 "sdk_source_timestamp_us": 123, "exposure_time_verified": False,
                 "exposure_monotonic_ns_estimate": None}}, "camera_stats": {}}

    cameras = SimpleNamespace(config={"cameras": [{"id": c} for c in CAMERA_IDS]}, ready={},
                              check_health=lambda: None, capture=capture)
    session = WristCaptureSession(tmp_path, plan, cameras)
    for i in range(401):
        stamp = 1_000_000_000 + i * 5_000_000
        monkeypatch.setattr(feedback_module.time, "monotonic_ns", lambda s=stamp: s)
        states = {group: SimpleNamespace(position=q[7 * j:7 * (j + 1)] + .001,
                  velocity=np.zeros(7), torque=np.full(7, .1), published_monotonic_ns=stamp,
                  tick=i, sample_tick=i) for j, group in enumerate(ARM_GROUP_NAMES)}
        session.observe(states)
    event = {"id": "left_001", "use": "fit", "gripper_frame": "arm_link7_l",
             "stable_window_monotonic_ns_estimate": [1_000_000_000, 3_000_000_000], "desired_arm_q_rad": q.tolist()}
    session.capture(event)
    assert calls == [("left_001_fit", 2_000_000_000, 3_000_000_000, ("wrist_left",))]
    sample = json.loads((tmp_path / "samples.jsonl").read_text())
    assert set(sample["cameras"]) == {"wrist_left"}
    observation = sample["cameras"]["wrist_left"]
    np.testing.assert_allclose(observation["observed_q_rad"], q + .001)
    np.testing.assert_allclose(observation["T_body_face_gripper"],
                               relative_gripper_transform(session.kinematics, q + .001, "arm_link7_l"))
    assert len(sample["stable_feedback_window"]) == 401
    assert all(set(s["groups"]) == set(ARM_GROUP_NAMES) for s in sample["stable_feedback_window"])
    manifest = json.loads((tmp_path / "dataset_manifest.json").read_text())
    assert manifest["waist_motor_data_recorded"] is False
    assert manifest["camera_intrinsics"] is None and manifest["extrinsic_solution"] is None
    with pytest.raises(FileExistsError):
        session.capture(event)


def test_sparse_wrist_coverage_uses_fit_images_from_each_active_camera(tmp_path):
    records = []
    (tmp_path / "dataset_manifest.json").write_text(json.dumps({"camera_config": {"cameras": [{"id": c} for c in CAMERA_IDS]}}))
    for i, (camera, use, offset) in enumerate(((CAMERA_IDS[0], "fit", 60), (CAMERA_IDS[1], "fit", 800), (CAMERA_IDS[0], "validation", 800))):
        image = np.full((HEIGHT, WIDTH, 3), 245, np.uint8)
        for y in range(9):
            for x in range(12):
                if (x + y) % 2 == 0:
                    image[200 + y * 30:200 + (y + 1) * 30, offset + x * 30:offset + (x + 1) * 30] = 0
        path = tmp_path / f"{i}.png"
        assert cv2.imwrite(str(path), image)
        records.append({"id": str(i), "use": use, "cameras": {camera: {"image": path.name, "sha256": digest(path)}}})
    (tmp_path / "samples.jsonl").write_text("\n".join(map(json.dumps, records)))
    result = generate_coverage(tmp_path, workers=2)
    assert result["cameras"]["wrist_left"]["detected_validation_images"] == 1
    assert result["cameras"]["wrist_right"]["detected_fit_images"] == 1
    left = np.load(tmp_path / "coverage/wrist_left_counts.npy")
    assert left[300, 180] == 1 and left[300, 1000] == 0


def test_dry_cli_never_opens_hardware_or_cameras(plan, tmp_path, monkeypatch):
    import real.Wrist_calibration.wrist_extrinsic_capture as module
    import real.Wrist_calibration.camera_capture as cameras
    monkeypatch.setattr(module, "prepare_extrinsic_plan", lambda *a, **kw: plan)

    def forbidden(*a, **kw):
        raise AssertionError("Dry-run must not open cameras or robot control")

    monkeypatch.setattr(module, "execute", forbidden)
    monkeypatch.setattr(cameras, "WristCameraCapture", forbidden)
    output = tmp_path / "run"
    main(["--dry-run", "--output", str(output)])
    report = json.loads((output / "run_report.json").read_text())
    assert report["completed"] and not report["hardware_commands_enabled"]
    assert report["capture_events_written"] == 96 and report["images_written"] == 0


def test_camera_failure_prevents_control_startup(plan, tmp_path, monkeypatch):
    import real.Wrist_calibration.wrist_extrinsic_capture as module
    import real.Wrist_calibration.camera_capture as cameras
    monkeypatch.setattr(module, "prepare_extrinsic_plan", lambda *a, **kw: plan)

    def failed_camera(*a, **kw):
        raise RuntimeError("Native camera mode unavailable")

    def forbidden_control(*a, **kw):
        pytest.fail("Arm control started after a camera failure")

    monkeypatch.setattr(cameras, "WristCameraCapture", failed_camera)
    monkeypatch.setattr(module, "execute", forbidden_control)
    output = tmp_path / "failed_camera"
    with pytest.raises(RuntimeError, match="Native camera mode"):
        main(["eth0", "--execute", "--output", str(output)])
    report = json.loads((output / "run_report.json").read_text())
    assert not report["hardware_execution_entered"] and not report["completed"]


def test_homing_respects_tighter_wrist_limits(plan, tmp_path):
    from real.Wrist_calibration.startup_homing import preflight_homing
    from real.common.motion import prepare_homing
    q = np.zeros(14)
    report = preflight_homing(plan, prepare_homing(plan, q), tmp_path)
    assert report["passed"] and report["sampled_configurations"] >= 2
    q[12] = np.deg2rad(23)
    # The common homing planner rejects measured starts outside the task limits.
    with pytest.raises(ValueError):
        prepare_homing(plan, q)
    bad = replace(plan, upper=plan.upper + 10)
    with pytest.raises(ValueError):
        preflight_homing(bad, prepare_homing(bad, np.zeros(14)), tmp_path)
