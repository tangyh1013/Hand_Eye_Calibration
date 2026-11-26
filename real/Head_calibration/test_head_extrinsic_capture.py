"""The new capture plan reuses arm-only control and never needs intrinsics to log."""

import json
from pathlib import Path

import mujoco
import numpy as np
import pytest

from real.Head_calibration.head_camera_plan import prepare_head_plan, build_head_homing_scene
from real.common.replay import SDK_ROOT
from sim.Head_calibration.aligned_head_scene import build_scene
from sim.Head_calibration.head_extrinsic_motion import DEFAULT_EXTRINSIC_TRAJECTORY

CONFIG = Path(__file__).with_name("head_camera_robot_config.json")
pytestmark = pytest.mark.skipif(
    not DEFAULT_EXTRINSIC_TRAJECTORY.exists(), reason="Generate the head extrinsic trajectory first"
)


@pytest.fixture(scope="module")
def extrinsic_plan():
    return prepare_head_plan(DEFAULT_EXTRINSIC_TRAJECTORY, CONFIG, SDK_ROOT, speed=1)


def test_extrinsic_plan_has_separate_fit_and_validation_and_no_waist(extrinsic_plan):
    plan = extrinsic_plan
    captures = [s.capture for s in plan.segments if s.capture]
    assert sum(c["use"] == "fit" for c in captures) == 60
    assert sum(c["use"] == "validation" for c in captures) == 12
    assert plan.calibration_task == "head_extrinsic_only"
    assert plan.geometry_verification["extrinsic_excitation"]["multi_axis_excitation_passed"]
    assert plan.capture_reference_frame == "body_face"
    assert not plan.record_raw_telemetry
    assert all("waist" not in name for name in plan.joint_names)
    assert all(np.array_equal(s.target[:7], np.zeros(7)) for s in plan.segments)
    assert all(s.target[12] <= np.deg2rad(22) and s.hold_s == 2 for s in plan.segments if s.capture)
    export = plan.export()
    assert not export["formal_intrinsics_required_for_capture"]
    assert not export["solve_during_capture"]


def test_extrinsic_homing_uses_same_attachment_as_trajectory(extrinsic_plan):
    _, both_model, both = build_head_homing_scene(extrinsic_plan.planning_profile)
    _, right_model, right = build_scene(extrinsic_plan.planning_profile)
    for q in (np.zeros(7), next(s.target[7:] for s in extrinsic_plan.segments if s.capture)):
        both.qpos[:] = np.r_[np.zeros(7), q]
        right.qpos[:] = q
        mujoco.mj_fwdPosition(both_model, both)
        mujoco.mj_fwdPosition(right_model, right)
        np.testing.assert_allclose(both.geom_xpos, right.geom_xpos, atol=1e-12)
        np.testing.assert_allclose(both.geom_xmat, right.geom_xmat, atol=1e-12)
    np.testing.assert_array_equal(both_model.geom_contype, right_model.geom_contype)
    np.testing.assert_array_equal(both_model.geom_conaffinity, right_model.geom_conaffinity)


@pytest.mark.parametrize("change", ["rules", "profile", "j6"])
def test_modified_extrinsic_plan_is_rejected(tmp_path, change):
    source = json.loads(DEFAULT_EXTRINSIC_TRAJECTORY.read_text())
    for key in ("scene", "alignment_profile"):
        source[key] = str(DEFAULT_EXTRINSIC_TRAJECTORY.parent / source[key])
    if change == "rules":
        source["generation"]["planning_rules"]["minimum_corner_spacing_px"] = 8
    elif change == "profile":
        source["alignment_profile_sha256"] = "0" * 64
    else:
        source["segments"][0]["target_qpos"][5] = np.deg2rad(23)
    file = tmp_path / "changed.json"
    file.write_text(json.dumps(source))
    with pytest.raises(ValueError):
        prepare_head_plan(file, CONFIG, SDK_ROOT)


def test_extrinsic_offline_replay_never_opens_hardware(tmp_path, monkeypatch):
    from real.Head_calibration import head_camera_sim_to_real as entry

    def forbidden(*args, **kwargs):
        pytest.fail("dry-run must not execute hardware or image acquisition")

    monkeypatch.setattr(entry, "execute", forbidden)
    output = tmp_path / "dry"
    entry.main(["--dry-run", "--output", str(output)], default_plan=DEFAULT_EXTRINSIC_TRAJECTORY)
    report = json.loads((output / "run_report.json").read_text())
    assert report["completed"] and report["capture_events_written"] == 72
    assert report["image_pairs_written"] == 0
    assert not report["extrinsic_calibration_executed"]
    assert report["calibration_task"] == "head_extrinsic_only"
    assert not (output / "dataset_manifest.json").exists()
    events = [json.loads(s) for s in (output / "capture_events.jsonl").read_text().splitlines()]
    assert all(e["synthetic_feedback"] and e["reference_frame"] == "body_face" for e in events)
