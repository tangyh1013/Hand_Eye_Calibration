"""Right-arm head-calibration contracts; all checks run without DDS/hardware."""

from types import SimpleNamespace
from pathlib import Path
from dataclasses import replace
import json

import numpy as np
import pytest

from real.common.motion import ARM_GROUP_NAMES, Segment, prepare_homing
from real.common.runtime import FeedbackGuard, SettledReplay

RIGHT_NAMES = ARM_GROUP_NAMES["right_arm"]


def right_segment():
    return Segment(
        np.zeros(7),
        np.zeros(7),
        1.0,
        2.0,
        "right",
        {"id": "001", "use": "fit", "gripper_frame": "r_wrist"},
        RIGHT_NAMES,
    )


def test_capture_requires_two_continuous_stable_seconds():
    runner = SettledReplay([right_segment()], position_tolerance=0.03)
    for elapsed in (0.0, 1.0, 2.0, 2.999):
        assert runner.step(elapsed, np.zeros(7), np.zeros(7))[3] is None
    event = runner.step(3.0, np.zeros(7), np.zeros(7))[3]
    assert event["stable_duration_s"] == 2.0
    assert event["stable_start_elapsed_s"] == 1.0
    assert runner.done


def test_motion_during_dwell_restarts_the_full_two_seconds():
    runner = SettledReplay([right_segment()], position_tolerance=0.03)
    for t in (0.0, 1.0, 1.3):
        runner.step(t, np.zeros(7), np.zeros(7))
    disturbed = np.array([0.04, 0, 0, 0, 0, 0, 0])
    runner.step(1.4, disturbed, np.zeros(7))
    runner.step(1.5, np.zeros(7), np.zeros(7))
    runner.step(1.6, np.zeros(7), np.zeros(7))
    assert runner.step(3.59, np.zeros(7), np.zeros(7))[3] is None
    assert runner.step(3.601, np.zeros(7), np.zeros(7))[3]["stable_duration_s"] >= 2.0


def test_right_only_replay_rejects_dual_arm_vectors_and_nan():
    for q, dq in [(np.zeros(14), np.zeros(7)), (np.zeros(7), np.full(7, np.nan))]:
        with pytest.raises(ValueError):
            SettledReplay([right_segment()]).step(0.0, q, dq)
    with pytest.raises(ValueError):
        Segment(np.zeros(14), np.zeros(7), 1.0, 2.0, "right", None, RIGHT_NAMES)


def test_right_only_feedback_and_homing_need_no_left_controller():
    plan = SimpleNamespace(
        groups={"right_arm": RIGHT_NAMES},
        joint_names=RIGHT_NAMES,
        lower=np.full(7, -3.0),
        upper=np.full(7, 3.0),
        torque_limits={"right_arm": np.full(7, 19.0)},
        speed=0.5,
        max_velocity=0.30,
        max_acceleration=0.50,
    )
    state = SimpleNamespace(
        position=np.zeros(7),
        velocity=np.zeros(7),
        torque=np.zeros(7),
        tick=1,
        published_monotonic_ns=10_000_000_000,
        motor_status=np.full(7, 0x27, np.uint32),
        temperature=np.full((7, 2), 25.0),
    )
    guard = FeedbackGuard(plan)
    guard.check({"right_arm": state}, 10.0, np.zeros(7))
    assert guard.start_ready({"right_arm": state})
    homing = prepare_homing(plan, np.full(7, 0.4))
    assert homing.joint_names == RIGHT_NAMES
    assert np.all(homing.target == 0)
    assert 1.875 * 0.4 / homing.move_s <= 0.15 + 1e-10


@pytest.fixture(scope="module")
def head_plan():
    from real.Head_calibration.head_camera_plan import SIM_PLAN, prepare_head_plan
    from real.common.replay import SDK_ROOT

    return prepare_head_plan(
        SIM_PLAN, Path(__file__).with_name("head_camera_robot_config.json"), SDK_ROOT
    )


def test_actual_plan_preserves_stops_with_j6_cap_and_two_second_dwell(head_plan):
    source = json.loads(head_plan.source_path.read_text())
    assert tuple(head_plan.groups) == ("right_arm",)
    assert head_plan.capture_position_tolerance == 0.03
    assert sum(s.capture is not None for s in head_plan.segments) == len(source["captures"]) > 30
    assert head_plan.upper[5] == np.deg2rad(22.0)
    assert all(s.target[5] <= head_plan.upper[5] for s in head_plan.segments)
    assert [s.capture["id"] for s in head_plan.segments if s.capture] == [
        c["id"] for c in source["captures"]
    ]
    for segment, raw in zip(head_plan.segments, source["segments"], strict=True):
        np.testing.assert_array_equal(segment.target, raw["target_qpos"])
        assert segment.move_s == raw["move_s"] / 0.5
        assert segment.hold_s == (2.0 if raw["capture"] else raw["hold_s"])
        if raw["capture"]:
            assert raw["hold_s"] == 2.0
        assert segment.joint_names == RIGHT_NAMES


def test_assembly_comparison_accepts_roundoff_but_rejects_model_changes():
    from copy import deepcopy
    from real.Head_calibration.head_camera_plan import SIM_PLAN, validate_assembly

    reference = json.loads(SIM_PLAN.read_text())["assembly"]
    rounded = deepcopy(reference)
    rounded["arms"]["right"]["T_arm_link7_board"][0][0] += 3e-15
    validate_assembly(rounded, reference)
    for change in ("translation", "nan", "shape", "metadata"):
        modified = deepcopy(reference)
        position = modified["arms"]["right"]["board_center_base_m"]
        if change == "translation":
            position[0] += 1e-6
        elif change == "nan":
            position[0] = float("nan")
        elif change == "shape":
            position.append(0.0)
        else:
            modified["board"]["square_size_m"] += 1e-15
        with pytest.raises(ValueError, match="Board assembly"):
            validate_assembly(modified, reference)


def test_full_offline_replay_records_stable_windows_and_actual_wrist_fk(tmp_path, monkeypatch):
    from real.Head_calibration import head_camera_sim_to_real as entry

    def never_execute(*args, **kwargs):
        pytest.fail("Offline entry reached hardware execution")

    monkeypatch.setattr(entry, "execute", never_execute)
    output = tmp_path / "offline"
    entry.main(["--dry-run", "--output", str(output)])
    report = json.loads((output / "run_report.json").read_text())
    assert report["completed"] and not report["hardware_commands_enabled"]
    config = json.loads((output / "robot_config.json").read_text())
    assert tuple(config["controllers"]) == ("right_arm",)
    assert (output / "initial_position_ready.json").is_file()
    source = json.loads((output / "source_simulation_trajectory.json").read_text())
    assert report["capture_events_written"] == len(source["captures"]) > 30
    events = [json.loads(line) for line in (output / "capture_events.jsonl").read_text().splitlines()]
    assert len({e["id"] for e in events}) == len(source["captures"])
    for event, capture in zip(events, source["captures"], strict=True):
        assert event["id"] == capture["id"]
        assert event["synthetic_feedback"]
        assert event["stable_duration_s"] >= 2.0
        assert tuple(event["observed"]) == ("right_arm",)
        assert len(event["desired_arm_q_rad"]) == 7
        np.testing.assert_allclose(
            event["T_base_gripper_assuming_locked_waist"], capture["T_base_wrist"], atol=1e-8
        )


def test_real_entry_rejects_original_trajectory_that_reaches_stall_region():
    from real.Head_calibration.head_camera_plan import SIM_DIR, prepare_head_plan
    from real.common.replay import SDK_ROOT

    with pytest.raises(ValueError, match="replanned head trajectory"):
        prepare_head_plan(
            SIM_DIR / "artifacts/head_right_motion/trajectory.json",
            Path(__file__).with_name("head_camera_robot_config.json"), SDK_ROOT,
        )


def test_recorded_stalled_wrist_cannot_be_counted_as_a_capture():
    target = np.zeros(7)
    target[5] = 0.5256876111967489
    segment = replace(right_segment(), target=target, capture={"id": "058"})
    runner = SettledReplay([segment], position_tolerance=0.03)
    with pytest.raises(TimeoutError, match=r"capture=058.*desired_q_rad=0.525688, observed_q_rad=0.442735"):
        for elapsed in np.arange(0, 8.02, 0.005):
            observed = segment.sample(elapsed)[0]
            observed[5] = min(observed[5], 0.442735)
            assert runner.step(float(elapsed), observed, np.zeros(7))[3] is None


def test_homing_uses_new_board_geometry_and_rejects_invalid_start(head_plan, tmp_path):
    from real.Head_calibration.head_camera_plan import preflight_head_homing

    homing = prepare_homing(head_plan, np.full(7, 0.01))
    assert preflight_head_homing(head_plan, homing, tmp_path)["passed"]
    invalid = replace(homing, origin=np.full(7, 20.0))
    with pytest.raises(RuntimeError, match="firmware Hold retained"):
        preflight_head_homing(head_plan, invalid, tmp_path)


@pytest.mark.parametrize("failure", [None, "left_arm_drift", "preflight_rejected"])
def test_right_only_real_lifecycle_with_fake_hardware(head_plan, failure):
    from real.Wrist_calibration.test_sim_to_real import HardwareLifecycleTests

    plan = replace(head_plan, segments=(right_segment(),))
    result, history, records = HardwareLifecycleTests().run_fake(failure, source_plan=plan)
    assert "observe_fixed_left" in history
    assert "send_left_arm" not in history
    assert "send_waist" not in history
    assert history.index("close") < history.index("observer_close") < history.index("telemetry_close")
    if failure:
        assert isinstance(result, RuntimeError)
        assert records == []
        if failure == "preflight_rejected":
            assert "resume" not in history
            assert "send_right_arm" not in history
        else:
            assert "Read-only left arm" in str(result)
    else:
        assert result["completed"]
        assert "send_right_arm" in history
        assert len(records) == 1
        record = records[0]
        assert tuple(record["observed"]) == ("right_arm",)
        assert record["stable_duration_s"] >= 2.0
        assert len(record["desired_arm_q_rad"]) == 7
        assert record["read_only_left_arm_q_rad"] == [0.0] * 7
        start, end = record["stable_window_monotonic_ns_estimate"]
        assert end - start >= 2_000_000_000
