"""Offline contract checks; fake devices only, never DDS or real commands."""

from dataclasses import replace
import json
from types import SimpleNamespace
import sys

import cv2
import numpy as np
import pytest

from real.common.motion import Segment, WAIST_NAMES, digest
from real.Head_Chassis_calibration import runtime
from real.Head_Chassis_calibration.cameras import select_frames
from real.Head_Chassis_calibration.dataset import CaptureSession
from real.Head_Chassis_calibration.head_chassis_sim_to_real import dry_run, write_inputs
from real.Head_Chassis_calibration.observer import FixedBodyGuard
from real.Head_Chassis_calibration.plan import HOME, CAMERA_IDS, prepare_plan


@pytest.fixture(scope="module")
def plan():
    return prepare_plan()


def state(q=HOME, timestamp=1_000_000_000):
    return SimpleNamespace(
        position=np.array(q),
        velocity=np.zeros(4),
        torque=np.zeros(4),
        motor_status=np.full(4, 0x27, dtype=np.uint32),
        temperature=np.full((4, 2), 25.0),
        tick=timestamp,
        sample_tick=timestamp,
        published_monotonic_ns=timestamp,
    )


def body_sample(timestamp=1_000_000_000):
    return {
        "received_monotonic_ns": timestamp,
        "tick": 1,
        "base_position_rad": [0.0] * 8,
        "waist_position_rad": HOME.tolist(),
        "arm_position_rad": [0.0] * 14,
    }


def test_portable_plan_scope_speed_first_axis_and_full_replay(plan, tmp_path):
    assert set(plan.config["controllers"]) == {"waist"}
    assert tuple(plan.groups["waist"]) == WAIST_NAMES
    report = dry_run(plan)
    assert report["completed"] and report["capture_count"] == 48
    assert [e["use"] for e in report["capture_events"]].count("validation") == 8
    assert report["hardware_opened"] is False
    observed = [0.601, -0.69, 0.01, 0.0]
    adjusted = plan.from_observed_start(observed)
    for s in adjusted.segments:
        assert s.origin[0] == s.target[0] == 0.601
    np.testing.assert_array_equal(adjusted.segments[0].origin, observed)
    assert dry_run(adjusted)["completed"]
    write_inputs(tmp_path, adjusted)
    settings = json.loads((tmp_path / "robot_config.json").read_text())["controllers"]
    assert set(settings) == {"waist"}
    assert settings["waist"]["initial_positions"] == observed
    for q in ([0.61, -0.7, 0, 0], [0.6, 0, 0, 0], [0.6, -0.7, np.nan, 0]):
        with pytest.raises(ValueError):
            plan.from_observed_start(q)
    with pytest.raises(ValueError):
        prepare_plan(speed=1.01)
    copied = tmp_path / "trajectory.json"
    copied.write_bytes(plan.source_path.read_bytes() + b" ")
    copied.with_suffix(".sha256").write_text(digest(plan.source_path))
    with pytest.raises(ValueError, match="checksum"):
        prepare_plan(copied)
    with pytest.raises(ValueError, match="Segment"):
        Segment(np.zeros(4), np.zeros(4), 1, 2, "waist", None, ("a", "b", "c", "d"))


def test_cli_defaults_to_dry_run_without_opening_hardware(tmp_path, monkeypatch):
    from real.Head_Chassis_calibration import head_chassis_sim_to_real as entry
    from real.Head_Chassis_calibration import cameras, observer

    def forbidden(*args, **kwargs):
        pytest.fail("Default CLI tried to open hardware")

    monkeypatch.setattr(cameras, "CameraCapture", forbidden)
    monkeypatch.setattr(observer, "FixedBodyObserver", forbidden)
    monkeypatch.setattr(runtime, "execute", forbidden)
    monkeypatch.setattr(entry, "PROJECT_ROOT", tmp_path)
    output = tmp_path / "output" / "default_cli"
    monkeypatch.setattr(
        sys, "argv", ["head_chassis_sim_to_real.py", "eth0", "--output", str(output)]
    )
    entry.legacy_main()
    report = json.loads((output / "run_report.json").read_text())
    assert report["mode"] == "dry_run" and report["completed"]
    assert report["hardware_opened"] is False and report["images_saved"] == 0
    assert not (output / "images").exists()


def test_four_camera_cluster_advances_past_unsynchronized_earliest_frame():
    start = 1_000_000_000
    frames = {
        c: [{"exposure_monotonic_ns_estimate": start + t} for t in (0, 33_000_000)]
        for c in CAMERA_IDS
    }
    frames[CAMERA_IDS[-1]] = [{"exposure_monotonic_ns_estimate": start + 30_000_000}]
    selected = select_frames(frames, start, start + 1_000_000_000)
    assert (
        selected[CAMERA_IDS[0]]["exposure_monotonic_ns_estimate"] == start + 33_000_000
    )
    frames[CAMERA_IDS[-1]] = [{"exposure_monotonic_ns_estimate": start + 90_000_000}]
    with pytest.raises(RuntimeError, match="skew"):
        select_frames(frames, start, start + 1_000_000_000)
    frames[CAMERA_IDS[-1]] = [{"exposure_monotonic_ns_estimate": start + 101_000_000}]
    with pytest.raises(RuntimeError, match="Missing"):
        select_frames(frames, start, start + 1_000_000_000)


def test_fixed_body_interlock_checks_arms_wheels_and_staleness():
    guard = FixedBodyGuard()
    sample = body_sample()
    guard.check(sample, 1_000_000_000)
    sample["base_position_rad"][3] = 0.03
    with pytest.raises(RuntimeError, match="encoder"):
        guard.check(sample, 1_000_000_000)
    sample = body_sample()
    sample["arm_position_rad"][0] = 0.04
    with pytest.raises(RuntimeError, match="arms"):
        guard.check(sample, 1_000_000_000)
    with pytest.raises(RuntimeError, match="stale"):
        guard.check(body_sample(), 2_000_000_000)


def test_dataset_saves_exposure_measured_waist_fk_and_four_images(
    plan, tmp_path, monkeypatch
):
    plan = replace(plan, segments=(plan.segments[0],))

    class Cameras:
        ready = {"fake": True}

        def check_health(self):
            pass

        def capture(self, cid, target, end):
            assert target == 2_000_000_000 and end == 3_000_000_000
            return {
                "images": {
                    c: {
                        "image": f"images/{c}/{cid}.png",
                        "exposure_monotonic_ns_estimate": target + (i + 1) * 2_000_000,
                    }
                    for i, c in enumerate(CAMERA_IDS)
                },
                "camera_stats": {},
            }

    session = CaptureSession(tmp_path, plan, Cameras())
    import real.common.capture_feedback as feedback_module

    for timestamp, delta in ((2_000_000_000, 0.0), (2_010_000_000, 0.004)):
        monkeypatch.setattr(feedback_module.time, "monotonic_ns", lambda: timestamp)
        session.observe({"waist": state(HOME + [0, delta, 0, 0], timestamp)})
    event = {
        "id": "001",
        "use": "fit",
        "desired_waist_q_rad": HOME.tolist(),
        "stable_window_monotonic_ns_estimate": [1_000_000_000, 3_000_000_000],
        "fixed_body_check": body_sample(),
    }
    session.capture(event)
    session.finish(True)
    sample = json.loads((tmp_path / event["sample"]).read_text())
    assert sample["four_camera_exposure_skew_ns"] == 6_000_000
    base_mounts = []
    for i, camera in enumerate(CAMERA_IDS):
        row = sample["cameras"][camera]
        np.testing.assert_allclose(
            row["observed_q_rad"], HOME + [0, 0.0008 * (i + 1), 0, 0]
        )
        assert row["joint_names"] == list(WAIST_NAMES)
        assert np.shape(row["T_base_body_face"]) == (4, 4)
        base_mounts.append(row["T_base_waist_link1"])
    np.testing.assert_array_equal(base_mounts[0], base_mounts[-1])
    assert not np.array_equal(
        sample["cameras"][CAMERA_IDS[0]]["T_base_body_face"],
        sample["cameras"][CAMERA_IDS[-1]]["T_base_body_face"],
    )
    assert (tmp_path / sample["feedback_history"]).is_file()
    manifest = json.loads((tmp_path / "dataset_manifest.json").read_text())
    assert manifest["completed"] and manifest["images_per_camera"] == 1
    assert manifest["board"]["square_size_m"] == 0.06
    assert manifest["camera_intrinsics"] is manifest["extrinsic_solution"] is None


class FakeWriter:
    def __init__(self):
        self.error = None
        self.count = 0
        self.records = []
        self.observe_feedback = None

    def submit(self, record):
        self.records.append(record)


def test_callback_holds_fixed_axis_and_waits_for_image_ack(plan, monkeypatch):
    target = HOME + [0, -0.05, 0.02, 0]
    segments = (
        Segment(HOME, target, 2, 2, "waist", {"id": "001", "use": "fit"}, WAIST_NAMES),
        Segment(target, HOME, 2, 0, "waist", None, WAIST_NAMES),
    )
    plan = replace(plan, segments=segments)
    writer = FakeWriter()
    observer = SimpleNamespace(check=body_sample)
    driver = runtime.WaistReplay(plan, writer, observer)
    clock = [1_000_000_000]
    monkeypatch.setattr(runtime.time, "monotonic_ns", lambda: clock[0])
    stopped = []
    loop = SimpleNamespace(dt=0.005, stop=lambda: stopped.append(True))
    waist = SimpleNamespace(get_state=lambda: state(driver.last_command, clock[0]))
    commands = []
    waist.set_positions = lambda q, **kw: commands.append((q.copy(), kw))
    for tick in range(1800):
        clock[0] += 5_000_000
        driver(loop, waist)
        if driver.pending_count is not None:
            break
    else:
        pytest.fail("no capture event")
    elapsed = driver.elapsed
    for _ in range(30):
        clock[0] += 5_000_000
        driver(loop, waist)
    assert driver.elapsed == elapsed and len(writer.records) == 1
    assert writer.records[0]["stable_duration_s"] >= 2
    writer.count = 1
    for _ in range(1000):
        if stopped:
            break
        clock[0] += 5_000_000
        driver(loop, waist)
    assert stopped
    for q, kwargs in commands:
        assert q[0] == 0.6
        assert kwargs["velocities"][0] == kwargs["accelerations"][0] == 0
        assert "torques" not in kwargs
    assert driver.replay.done


@pytest.mark.parametrize(
    "fault",
    ["first_axis", "tracking", "temperature", "drive", "stale", "writer", "camera"],
)
def test_callback_faults_before_publishing(plan, monkeypatch, fault):
    writer = FakeWriter()
    driver = runtime.WaistReplay(plan, writer, SimpleNamespace(check=body_sample))
    current = state()
    monkeypatch.setattr(runtime.time, "monotonic_ns", lambda: 1_000_000_000)
    if fault == "first_axis":
        current.position[0] += 0.006
    if fault == "tracking":
        current.position[1] += 0.11
    if fault == "temperature":
        current.temperature[0, 0] = 76
    if fault == "drive":
        current.motor_status[0] = 0
    if fault == "stale":
        current.published_monotonic_ns = 1
    if fault == "writer":
        writer.error = ValueError("disk")
    if fault == "camera":

        def failed(states):
            raise RuntimeError("camera disconnected")

        writer.observe_feedback = failed
    published = []
    waist = SimpleNamespace(
        get_state=lambda: current, set_positions=lambda *a, **kw: published.append(a)
    )
    with pytest.raises(RuntimeError):
        driver(SimpleNamespace(dt=0.005), waist)
    assert not published


def test_execute_always_closes_robot_and_telemetry_on_callback_failure(
    plan, tmp_path, monkeypatch
):
    calls = []
    robot = SimpleNamespace(
        controllers={"waist": None},
        close=lambda: calls.append("close"),
        add_control_loop=lambda *a: calls.append("registered"),
    )
    waist = SimpleNamespace(
        joint_chain=SimpleNamespace(names=WAIST_NAMES),
        reset_commanded_positions=lambda **kw: None,
        set_base_acceleration=lambda value: None,
        get_state=lambda: state(),
    )
    robot.get_waist_controller = lambda name: waist

    def fail():
        raise RuntimeError("injected callback failure")

    robot.run_control_loops = fail

    def load(**kwargs):
        assert kwargs["load_visualizers"] is False
        return robot

    monkeypatch.setitem(
        sys.modules,
        "stark_sdk_py.robot",
        SimpleNamespace(Robot=SimpleNamespace(load_from_config=load)),
    )
    monkeypatch.setitem(
        sys.modules,
        "stark_telemetry",
        SimpleNamespace(
            configure=lambda value: calls.append(value),
            shutdown=lambda: calls.append("shutdown"),
        ),
    )
    with pytest.raises(RuntimeError, match="injected"):
        runtime.execute(
            plan, tmp_path, "eth0", FakeWriter(), SimpleNamespace(check=body_sample)
        )
    assert calls == [False, "registered", "close", "shutdown"]


def test_coverage_selects_large_board_and_excludes_holdout(tmp_path):
    from real.Head_Chassis_calibration.coverage import generate_coverage

    samples = []
    for cid, use, offset in (("001", "fit", 150), ("002", "validation", 900)):
        image = np.full((1264, 1632, 3), 245, np.uint8)
        for x0, y0, pitch in ((offset, 210, 32), (650, 820, 12)):
            for y in range(9):
                for x in range(12):
                    if (x + y) % 2 == 0:
                        image[
                            y0 + y * pitch : y0 + (y + 1) * pitch,
                            x0 + x * pitch : x0 + (x + 1) * pitch,
                        ] = 0
        path = tmp_path / f"{cid}.png"
        assert cv2.imwrite(str(path), image)
        samples.append(
            {
                "id": cid,
                "use": use,
                "cameras": {
                    c: {"image": path.name, "sha256": digest(path)} for c in CAMERA_IDS
                },
            }
        )
    (tmp_path / "samples.jsonl").write_text("\n".join(json.dumps(s) for s in samples))
    report = generate_coverage(tmp_path, workers=2)
    assert report["fit_stops_detected_in_all_four"] == 1
    for camera in CAMERA_IDS:
        count = np.load(tmp_path / "coverage" / f"{camera}_counts.npy")
        assert count[300, 250] == 1 and count[300, 1000] == 0 and count[850, 680] == 0
        assert report["cameras"][camera]["detected_validation_images"] == 1
        assert (tmp_path / "coverage" / f"{camera}_detection_check.png").is_file()
    assert (tmp_path / "coverage" / "coverage_four.png").is_file()
