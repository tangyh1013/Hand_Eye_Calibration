"""Right-arm head-calibration contracts; all checks run without DDS/hardware."""

from types import SimpleNamespace
from pathlib import Path
from dataclasses import replace
import json

import numpy as np
import pytest

from real.common.motion import ARM_GROUP_NAMES, ARM_NAMES, Segment, prepare_homing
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
    assert tuple(head_plan.groups) == ("left_arm", "right_arm")
    assert head_plan.calibration_hold_groups == ("left_arm",)
    assert head_plan.capture_position_tolerance == 0.03
    assert sum(s.capture is not None for s in head_plan.segments) == len(source["captures"]) > 30
    assert head_plan.upper[12] == np.deg2rad(22.0)
    assert all(s.target[12] <= head_plan.upper[12] for s in head_plan.segments)
    assert [s.capture["id"] for s in head_plan.segments if s.capture] == [
        c["id"] for c in source["captures"]
    ]
    for segment, raw in zip(head_plan.segments, source["segments"], strict=True):
        np.testing.assert_array_equal(segment.target[7:], raw["target_qpos"])
        np.testing.assert_array_equal(segment.target[:7], np.zeros(7))
        np.testing.assert_array_equal(segment.origin[:7], np.zeros(7))
        assert segment.move_s == raw["move_s"] / 0.5
        assert segment.hold_s == (2.0 if raw["capture"] else raw["hold_s"])
        if raw["capture"]:
            assert raw["hold_s"] == 2.0
        assert segment.joint_names == ARM_NAMES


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
    assert tuple(config["controllers"]) == ("left_arm", "right_arm")
    assert report["startup_homing_groups"] == ["left_arm", "right_arm"]
    assert report["calibration_motion_groups"] == ["right_arm"]
    assert (output / "initial_position_ready.json").is_file()
    source = json.loads((output / "source_simulation_trajectory.json").read_text())
    from real.common.motion import GripperKinematics, WAIST_NAMES
    from sim.common.robot_model import URDF
    base_body = GripperKinematics(URDF).transform("body_face", dict(zip(WAIST_NAMES, source["fixed_waist_pose2_rad"])))
    assert report["capture_events_written"] == len(source["captures"]) > 30
    events = [json.loads(line) for line in (output / "capture_events.jsonl").read_text().splitlines()]
    assert len({e["id"] for e in events}) == len(source["captures"])
    for event, capture in zip(events, source["captures"], strict=True):
        assert event["id"] == capture["id"]
        assert event["synthetic_feedback"]
        assert event["stable_duration_s"] >= 2.0
        assert tuple(event["observed"]) == ("left_arm", "right_arm")
        assert len(event["desired_arm_q_rad"]) == 14
        assert event["desired_arm_q_rad"][:7] == [0.0] * 7
        assert event["reference_frame"] == "body_face"
        assert "assumed_fixed_waist_pose2_rad" not in event
        assert "T_base_gripper_assuming_locked_waist" not in event
        np.testing.assert_allclose(event["T_reference_gripper"],
            np.linalg.solve(base_body, capture["T_base_wrist"]), atol=1e-8)


def test_real_entry_rejects_unrestricted_trajectory_that_reaches_stall_region(tmp_path):
    from real.Head_calibration.head_camera_plan import SIM_PLAN, prepare_head_plan
    from real.common.replay import SDK_ROOT

    source = json.loads(SIM_PLAN.read_text())
    source.pop("site_constraints")
    source["segments"][0]["target_qpos"][5] = float(np.deg2rad(30))
    path = tmp_path / "unrestricted_trajectory.json"
    path.write_text(json.dumps(source))
    with pytest.raises(ValueError, match="replanned head trajectory"):
        prepare_head_plan(
            path,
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

    homing = prepare_homing(head_plan, np.full(14, 0.01))
    assert preflight_head_homing(head_plan, homing, tmp_path)["passed"]
    invalid = replace(homing, origin=np.full(14, 20.0))
    with pytest.raises(RuntimeError, match="firmware Hold retained"):
        preflight_head_homing(head_plan, invalid, tmp_path)


def test_dual_homing_geometry_matches_capture_scene_and_keeps_body_fixed():
    import mujoco
    from real.Head_calibration.head_camera_plan import build_head_homing_scene
    from sim.Head_calibration.head_camera_scene import build_scene

    _, model, data = build_head_homing_scene()
    _, reference_model, reference = build_scene()
    assert tuple(model.joint(i).name for i in range(model.njnt)) == ARM_NAMES
    for name in ("geom_xpos", "geom_xmat"):
        np.testing.assert_allclose(getattr(data, name), getattr(reference, name), atol=1e-12)
    np.testing.assert_array_equal(model.geom_contype, reference_model.geom_contype)
    np.testing.assert_array_equal(model.geom_conaffinity, reference_model.geom_conaffinity)
    fixed = {name: data.body(name).xpos.copy() for name in (
        "body_face", "left_front_camera_link", "right_front_camera_link", "r_wrist",
    )}
    left_board = data.body("left_calibration_board").xpos.copy()
    data.qpos[0] = -0.2
    mujoco.mj_fwdPosition(model, data)
    assert np.linalg.norm(data.body("left_calibration_board").xpos - left_board) > 0.01
    for name, pos in fixed.items():
        np.testing.assert_allclose(data.body(name).xpos, pos, atol=1e-12)


def test_dual_homing_rejects_intermediate_left_arm_collision(head_plan, tmp_path):
    import mujoco
    from real.Head_calibration.head_camera_plan import build_head_homing_scene, preflight_head_homing

    # The measured endpoint is clear, but the direct joint-space return crosses the torso.
    q = np.r_[
        [1.042945575463083, 0.05991876571089866, -1.7213095927365893,
         0.0556548612118819, -0.3887259219772854, 0.11925146664651642, -0.25454491826302417],
        np.zeros(7),
    ]
    _, model, data = build_head_homing_scene()
    baseline = {tuple(sorted(c.geom)): float(c.dist) for c in data.contact}
    data.qpos[:] = q
    mujoco.mj_fwdPosition(model, data)
    assert all(c.dist >= (baseline[tuple(sorted(c.geom))] - 0.0005
        if tuple(sorted(c.geom)) in baseline else -1e-5) for c in data.contact)
    with pytest.raises(RuntimeError, match="firmware Hold retained"):
        preflight_head_homing(head_plan, prepare_homing(head_plan, q), tmp_path)
    report = json.loads((tmp_path / "startup_homing.json").read_text())
    assert report["failure"] == "collision"
    assert 0 < report["rejected_at_fraction"] < 1


def test_dual_homing_still_rejects_right_j6_above_site_cap(head_plan):
    q = np.zeros(14)
    q[12] = np.deg2rad(22.1)
    with pytest.raises(ValueError, match="joint limits"):
        prepare_homing(head_plan, q)


@pytest.mark.parametrize("failure", [None, "left_hold_drift", "home_unsettled", "preflight_rejected"])
def test_dual_home_right_calibration_lifecycle_with_fake_hardware(head_plan, failure):
    from real.common.replay_test_support import FakeHardwareReplay

    target = np.zeros(14)
    target[7] = 0.05
    segment = Segment(np.zeros(14), target, 1.0, 2.0, "right", right_segment().capture)
    plan = replace(head_plan, segments=(segment,))
    commands = []
    initial = {"left_arm": [-0.2, 0, 0, 0, 0, 0, 0], "right_arm": [0.1, 0, 0, 0, 0, 0, 0]}
    result, history, records = FakeHardwareReplay().run_fake(
        failure, source_plan=plan, initial_positions=initial, command_log=commands,
    )
    assert "observe_fixed_left" not in history
    assert "send_waist" not in history
    assert history.index("close") < history.index("observer_close") < history.index("telemetry_close")
    if failure:
        assert isinstance(result, (RuntimeError, TimeoutError))
        assert records == []
        if failure == "preflight_rejected":
            assert "resume" not in history
            assert "send_right_arm" not in history
            assert "send_left_arm" not in history
        elif failure == "left_hold_drift":
            assert "pose2 hold drift" in str(result)
        else:
            assert "initial_position_ready" not in history
    else:
        assert result["completed"]
        assert "send_right_arm" in history
        assert "send_left_arm" in history
        assert history.index("homing_preflight") < history.index("resume")
        assert len(records) == 1
        record = records[0]
        assert tuple(record["observed"]) == ("left_arm", "right_arm")
        assert record["stable_duration_s"] >= 2.0
        assert len(record["desired_arm_q_rad"]) == 14
        assert record["desired_arm_q_rad"][:7] == [0.0] * 7
        for group in initial:
            first = next(c for c in commands if c["group"] == group)
            np.testing.assert_array_equal(first["q"], initial[group])
        left_after_home = [c for c in commands if c["group"] == "left_arm" and c["homed"]]
        assert left_after_home
        for c in left_after_home:
            for field in ("q", "dq", "ddq"):
                np.testing.assert_array_equal(c[field], np.zeros(7))
        assert any(c["group"] == "right_arm" and c["homed"] and c["q"][0] > 0 for c in commands)
        start, end = record["stable_window_monotonic_ns_estimate"]
        assert end - start >= 2_000_000_000


def test_head_disables_raw_body_recording_and_camera_fault_stops_control(head_plan):
    from real.common.replay_test_support import FakeHardwareReplay

    telemetry = []
    observed = []

    def camera_failure(states):
        assert tuple(states) == ("left_arm", "right_arm")
        observed.append(states)
        if len(observed) == 10:
            raise RuntimeError("head camera stream stale")

    result, history, records = FakeHardwareReplay().run_fake(
        source_plan=head_plan, telemetry_log=telemetry, observe_feedback=camera_failure)
    assert telemetry == [{"enabled": False, "topics": ()}]
    assert "head camera stream stale" in str(result)
    assert history.index("close") < history.index("telemetry_close")
    assert len(observed) == 10 and not records
