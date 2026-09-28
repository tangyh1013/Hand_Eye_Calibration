"""Exercise deployed handoff order and failure cleanup without loading the SDK."""

import json
from pathlib import Path
from types import SimpleNamespace

import hardware_session as hardware
import numpy as np
import pytest
from test_real_motion import Arm, Clock


@pytest.fixture
def rig(monkeypatch):
    clock = Clock()
    monkeypatch.setattr(hardware, "time", clock)
    events = []
    policy = json.loads((Path(hardware.__file__).parent / "policy.example.json").read_text())
    controllers = {f"{s}_arm": Arm(clock, 0.1 if s == "right" else 0) for s in ("left", "right")}
    for controller in controllers.values():
        controller.get_kp_gains = lambda: [400.0] * 7
        controller.get_kd_gains = lambda: [5.0] * 7
    robot = SimpleNamespace(
        controllers=controllers,
        get_controller=controllers.__getitem__,
        close=lambda: events.append("robot.close"),
    )
    request = {
        "arm": "left",
        "policy": policy,
        "plan": {
            "arms": {
                s: {"lower_rad": [-1.0] * 7, "upper_rad": [1.0] * 7} for s in ("left", "right")
            }
        },
        "effective_config": {
            "controllers": {
                n: {
                    "kp_default": [400.0] * 7,
                    "kd_default": [5.0] * 7,
                    "torque_max_limit": [10.0] * 7,
                }
                for n in controllers
            }
        },
    }
    gate = SimpleNamespace(
        wait_until_ready=lambda **kw: events.append("dds"),
        wait_until_arms_ready=lambda **kw: events.append("drives"),
        close=lambda: events.append("gate.close"),
    )
    mode = {"mode": "pc_control"}

    def query(**kwargs):
        events.append("pc.query")
        return mode

    client = SimpleNamespace(
        api_control_may_be_claimed=False,
        query_mode=query,
        close=lambda: events.append("client.close"),
    )
    monitor = SimpleNamespace(wait_until_ready=lambda **kw: events.append("hold"))

    def factory(**kwargs):
        events.append("robot.load")
        return robot

    module = SimpleNamespace(
        ArmDriveStartupGate=lambda interface: gate,
        LocalControllerControlClient=lambda: client,
        BridgeHandoffMonitor=lambda path: monitor,
        verify_post_handoff_arm_drives=lambda *a, **kw: events.append("stable"),
    )
    return SimpleNamespace(**locals())


def open_rig(rig, tmp_path):
    return hardware.open_session(
        rig.request,
        tmp_path / "config.json",
        "eth0",
        tmp_path / "bridge.log",
        rig.module,
        rig.factory,
    )


def test_gate_order_idle_hold_and_cleanup(rig, tmp_path):
    with open_rig(rig, tmp_path) as session:
        assert rig.events == [
            "dds",
            "drives",
            "gate.close",
            "pc.query",
            "client.close",
            "robot.load",
            "hold",
            "stable",
        ]
        assert not any(c.sent for c in rig.controllers.values())
        session.get_arm_state()
        session.set_arm_positions([0.02] * 7, [0.0] * 7)
        np.testing.assert_allclose(rig.controllers["right_arm"].sent[-1][0], [0.1] * 7)
    assert rig.events[-1] == "robot.close"


def test_wrong_pc_mode_blocks_robot_creation(rig, tmp_path):
    rig.mode["mode"] = "hold"
    with pytest.raises(RuntimeError, match="pc_control"), open_rig(rig, tmp_path):
        pytest.fail("Must not yield")
    assert "robot.load" not in rig.events
    assert "client.close" in rig.events


def test_hold_failure_closes_robot_without_commands(rig, tmp_path):
    def fail(**kwargs):
        raise RuntimeError("hold timeout")

    rig.monitor.wait_until_ready = fail
    with pytest.raises(RuntimeError, match="hold timeout"), open_rig(rig, tmp_path):
        pytest.fail("Must not yield")
    assert rig.events[-1] == "robot.close"
    assert not any(c.sent for c in rig.controllers.values())


def test_runtime_pd_mismatch_closes_robot(rig, tmp_path):
    rig.controllers["right_arm"].get_kp_gains = lambda: [1.0] * 7
    with pytest.raises(RuntimeError, match="runtime kp_default"), open_rig(rig, tmp_path):
        pytest.fail("Must not yield")
    assert rig.events[-1] == "robot.close"
    assert "hold" not in rig.events


def test_idle_stale_feedback_stops_session(rig, tmp_path):
    with open_rig(rig, tmp_path) as session:
        snapshot = rig.controllers["right_arm"].get_arm_state()
        rig.controllers["right_arm"].get_arm_state = lambda: snapshot
        with pytest.raises(RuntimeError, match="stale"):
            for _ in range(20):
                session.get_arm_state()
                rig.clock.sleep(0.02)


def test_idle_tracking_error_stops_before_send(rig, tmp_path):
    with open_rig(rig, tmp_path) as session:
        rig.controllers["right_arm"].q = [0.4] * 7
        with pytest.raises(RuntimeError, match="tracking"):
            session.get_arm_state()
        assert not any(c.sent for c in rig.controllers.values())


def test_interrupt_during_handoff_closes_robot(rig, tmp_path):
    def interrupt(**kwargs):
        raise KeyboardInterrupt

    rig.monitor.wait_until_ready = interrupt
    with pytest.raises(KeyboardInterrupt), open_rig(rig, tmp_path):
        pytest.fail("Must not yield")
    assert rig.events[-1] == "robot.close"


def test_deadline_guard_covers_final_hold(rig, tmp_path):
    with open_rig(rig, tmp_path) as session:
        rig.clock.sleep(0.2)
        with pytest.raises(RuntimeError, match="deadline"):
            session.get_arm_state()
