"""Hardware-free tests: invalid motion inputs must fail before SDK loading."""

import json
from pathlib import Path

import numpy as np
import play_calibration_motion as playback
import pytest
from motion import FeedbackGuard, interpolate, segment_duration, vector
from play_calibration_motion import replay


def test_rejects_truncated_or_nonfinite_vectors():
    for value in ([0] * 6, [0] * 8, [float("nan")] * 7, [float("inf")] * 7):
        with pytest.raises(ValueError):
            vector(value, "q")


def test_quintic_timing_respects_velocity_and_acceleration_limits():
    start, target = np.zeros(7), np.ones(7) * 0.5
    duration = segment_duration(start, target, 0.15, 0.3, 2)
    values = [interpolate(start, target, u, duration) for u in np.linspace(0, 1, 501)]
    assert max(np.max(np.abs(v)) for _, v in values) <= 0.15 + 1e-10
    velocities = np.array([v for _, v in values])
    assert np.abs(np.diff(velocities, axis=0) / (duration / 500)).max() <= 0.3 + 1e-4
    np.testing.assert_array_equal(values[0][0], start)
    np.testing.assert_array_equal(values[-1][0], target)
    np.testing.assert_array_equal(values[-1][1], np.zeros(7))


def state(tick, position=0):
    return {
        "tick": tick,
        "positions": [position] * 7,
        "velocities": [0.0] * 7,
        "torques": [0.0] * 7,
    }


def test_duplicate_tick_is_not_new_feedback():
    guard = FeedbackGuard(0.2, 0.1, np.ones(7))
    guard.check(state(1), 0, np.zeros(7))
    guard.check(state(1), 0.1, np.zeros(7))
    with pytest.raises(RuntimeError, match="stale"):
        guard.check(state(1), 0.21, np.zeros(7))


def test_tracking_error_and_backwards_tick_stop():
    guard = FeedbackGuard(0.2, 0.1, np.ones(7))
    guard.check(state(2), 0, np.zeros(7))
    with pytest.raises(RuntimeError):
        guard.check(state(1), 0.01, np.zeros(7))
    with pytest.raises(RuntimeError, match="tracking"):
        guard.check(state(3, 0.2), 0.02, np.zeros(7))


class Clock:
    def __init__(self):
        self.now = 0.0

    def monotonic(self):
        return self.now

    def sleep(self, duration):
        self.now += duration


class Arm:
    def __init__(self, clock, initial=0.0):
        self.clock, self.q, self.tick = clock, [initial] * 7, 0
        self.sent = []

    def get_arm_state(self):
        if self.clock.now > 15:
            raise KeyboardInterrupt
        self.tick += 1
        return {
            "tick": self.tick,
            "positions": self.q.copy(),
            "velocities": [0.0] * 7,
            "torques": [0.0] * 7,
        }

    def set_arm_positions(self, q, velocities):
        self.sent.append((q, velocities))
        self.q = q.copy()


def test_feedback_playback_settles_and_logs_without_sdk(monkeypatch, tmp_path):
    clock = Clock()
    monkeypatch.setattr(playback, "time", clock)
    controller = Arm(clock)
    policy = json.loads((Path(playback.__file__).parent / "policy.example.json").read_text())
    arm = {
        "lower_rad": [-1.0] * 7,
        "upper_rad": [1.0] * 7,
        "start_rad": [0.0] * 7,
        "poses": [{"name": "first", "positions_rad": [0.02] * 7}],
    }
    log = tmp_path / "events.jsonl"
    with pytest.raises(KeyboardInterrupt):
        replay(controller, arm, policy, [10.0] * 7, log)
    event = json.loads(log.read_text())
    assert event["pose"] == "first"
    np.testing.assert_allclose(event["observed"]["positions"], [0.02] * 7)
    assert controller.sent


def test_start_mismatch_sends_no_trajectory(monkeypatch, tmp_path):
    clock = Clock()
    monkeypatch.setattr(playback, "time", clock)
    controller = Arm(clock, initial=0.2)
    policy = json.loads((Path(playback.__file__).parent / "policy.example.json").read_text())
    arm = {
        "lower_rad": [-1.0] * 7,
        "upper_rad": [1.0] * 7,
        "start_rad": [0.0] * 7,
        "poses": [{"name": "first", "positions_rad": [0.02] * 7}],
    }
    with pytest.raises(RuntimeError, match="starting pose"):
        replay(controller, arm, policy, [10.0] * 7, tmp_path / "events.jsonl")
    assert not controller.sent


@pytest.fixture
def offline_inputs(tmp_path):
    import hashlib

    source = tmp_path / "robot.urdf"
    source.write_text(
        '<robot name="test">'
        + "".join(
            f'<joint name="arm_{side}_link{i}_joint"><limit lower="-1" upper="1"/></joint>'
            for side in ("left", "right")
            for i in range(1, 8)
        )
        + "</robot>"
    )
    plan = {
        "schema_version": 1,
        "units": "rad",
        "source_urdf": str(source),
        "source_urdf_sha256": hashlib.sha256(source.read_bytes()).hexdigest(),
        "arms": {
            side: {
                "joint_names": [f"arm_{side}_link{i}_joint" for i in range(1, 8)],
                "lower_rad": [-1.0] * 7,
                "upper_rad": [1.0] * 7,
                "start_rad": [0.0] * 7,
                "poses": [{"name": "first", "positions_rad": [0.02] * 7}],
            }
            for side in ("left", "right")
        },
    }
    config = {
        "controllers": {
            f"{side}_arm": {
                "type": "basic_arm",
                "kp_default": [400.0] * 7,
                "kd_default": [5.0] * 7,
                "torque_max_limit": [10.0] * 7,
                "torque_rated_limit": [5.0] * 7,
            }
            for side in ("left", "right")
        }
    }
    config["controllers"]["waist"] = {"type": "basic_waist"}
    policy = json.loads((Path(playback.__file__).parent / "policy.example.json").read_text())
    return plan, config, policy


def test_prepare_registers_both_arms_only(offline_inputs):
    request = playback.prepare(*offline_inputs, "left")
    assert set(request["effective_config"]["controllers"]) == {"left_arm", "right_arm"}
    assert "waist" in offline_inputs[1]["controllers"]


def test_missing_inactive_torque_limit_rejected(offline_inputs):
    del offline_inputs[1]["controllers"]["right_arm"]["torque_max_limit"]
    with pytest.raises(ValueError, match="right_arm requires explicit torque_max_limit"):
        playback.prepare(*offline_inputs, "left")


def test_inactive_plan_joint_mapping_checked(offline_inputs):
    offline_inputs[0]["arms"]["right"]["joint_names"].reverse()
    with pytest.raises(ValueError, match="Joint order"):
        playback.prepare(*offline_inputs, "left")


def test_default_cli_cannot_load_hardware(offline_inputs, monkeypatch, tmp_path):
    import sys

    files = []
    for name, data in zip(("plan", "config", "policy"), offline_inputs, strict=True):
        path = tmp_path / f"{name}.json"
        path.write_text(json.dumps(data))
        files.extend([f"--{name}", str(path)])
    monkeypatch.setattr(sys, "argv", ["play", *files, "--arm", "left"])
    monkeypatch.setattr(playback, "load_hardware", lambda *a: pytest.fail("Hardware imported"))
    playback.main()
