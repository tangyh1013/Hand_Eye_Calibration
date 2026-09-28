"""Dual-arm startup using the deployed durability hardware gates.

Imports here are hardware-free. DDS and SDK loading happen only in open_session.
"""

from __future__ import annotations

import importlib.util
import logging
import os
import signal
import sys
import time
from contextlib import contextmanager
from pathlib import Path

import numpy as np
from motion import FeedbackGuard, vector

LOGGER = logging.getLogger(__name__)
BENCH_ROOT = Path(__file__).resolve().parents[3] / "Stark/stark_eno_test"


def load_hardware(bench_root: Path):
    """Load the deployed helper without importing its runnable stress tests."""
    common = bench_root.resolve() / "durability/common"

    def load(name, path):
        spec = importlib.util.spec_from_file_location(name, path)
        if spec is None or spec.loader is None:
            raise ImportError(f"Cannot load hardware helper: {path}")
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        return module

    previous = sys.modules.get("_pose_replay")
    try:
        sys.modules["_pose_replay"] = load("_pose_replay", common / "_pose_replay.py")
        return load("_calibration_bench_hardware", common / "_hardware.py")
    finally:
        if previous is None:
            sys.modules.pop("_pose_replay", None)
        else:
            sys.modules["_pose_replay"] = previous


class DualArmSession:
    """Observe both arms and hold the inactive arm at measured startup position."""

    def __init__(self, robot, request: dict):
        self.controllers = {side: robot.get_controller(f"{side}_arm") for side in ("left", "right")}
        self.side = request["arm"]
        self.policy = request["policy"]
        self.arms = request["plan"]["arms"]
        self.guards = {
            side: FeedbackGuard(
                self.policy["stale_s"],
                self.policy["tracking_rad"],
                np.array(
                    request["effective_config"]["controllers"][f"{side}_arm"]["torque_max_limit"]
                ),
            )
            for side in self.controllers
        }
        self.desired: dict[str, np.ndarray] = {}
        self.last_observed_at: float | None = None

    def observe(self) -> dict:
        now = time.monotonic()
        if self.last_observed_at is not None:
            if now - self.last_observed_at > (
                self.policy["command_period_s"] + self.policy["max_loop_delay_s"]
            ):
                raise RuntimeError("Dual-arm control loop missed its deadline")
        states = {}
        for side, controller in self.controllers.items():
            state = controller.get_arm_state()
            q, dq = self.guards[side].check(state, now, self.desired.get(side))
            arm = self.arms[side]
            if np.any(q < arm["lower_rad"]) or np.any(q > arm["upper_rad"]):
                raise RuntimeError(f"{side} observed position exceeds joint limits")
            if np.max(np.abs(dq)) > self.policy["max_velocity_rad_s"]:
                raise RuntimeError(f"{side} observed velocity exceeds policy")
            states[side] = state
        self.last_observed_at = now
        return states

    def wait_fresh(self) -> dict:
        """Require changing positive ticks on both registered arms."""
        deadline = time.monotonic() + self.policy["state_timeout_s"]
        initial = {}
        changed = set()
        self.last_observed_at = None
        while time.monotonic() <= deadline:
            # Zero ticks are allowed only while waiting for the first DDS feedback.
            snapshots = {side: c.get_arm_state() for side, c in self.controllers.items()}
            for side, state in snapshots.items():
                for field in ("positions", "velocities", "torques"):
                    vector(state[field], field)
                tick = int(state["tick"])
                if tick <= 0:
                    if side in initial:
                        raise RuntimeError(f"{side} feedback tick became invalid")
                    continue
                self.guards[side].check(state, time.monotonic(), None)
                if side in initial and tick != initial[side]:
                    changed.add(side)
                initial.setdefault(side, tick)
            if changed == set(self.controllers):
                return self.observe()
            time.sleep(self.policy["command_period_s"])
        raise RuntimeError("Timed out waiting for fresh feedback on both arms")

    def capture_hold(self) -> None:
        states = self.wait_fresh()
        for side, state in states.items():
            if np.max(np.abs(state["velocities"])) > self.policy["settle_velocity_rad_s"]:
                raise RuntimeError(f"{side} arm is not stationary at startup")
            self.desired[side] = vector(state["positions"], "hold positions").copy()

    def get_arm_state(self):
        return self.observe()[self.side]

    def set_arm_positions(self, positions, velocities) -> None:
        if set(self.desired) != set(self.controllers):
            raise RuntimeError("Startup hold positions have not been captured")
        self.controllers[self.side].set_arm_positions(positions, velocities=velocities)
        self.desired[self.side] = vector(positions, "positions").copy()
        peer = "right" if self.side == "left" else "left"
        self.controllers[peer].set_arm_positions(self.desired[peer].tolist(), velocities=[0.0] * 7)


@contextmanager
def stop_signals():
    """Let SIGINT/SIGTERM unwind startup or playback through resource cleanup."""

    def interrupt(signum, frame):
        raise KeyboardInterrupt

    previous = {sig: signal.getsignal(sig) for sig in (signal.SIGINT, signal.SIGTERM)}
    try:
        for sig in previous:
            signal.signal(sig, interrupt)
        yield
    finally:
        for sig, handler in previous.items():
            signal.signal(sig, handler)


@contextmanager
def open_session(request, config_path, interface, bridge_log, hardware, robot_factory):
    """Perform deployed gates in order; always close a successfully loaded Robot."""
    policy = request["policy"]
    LOGGER.info("Waiting for DDS and both arm drives on %s", interface)
    gate = hardware.ArmDriveStartupGate(interface)
    try:
        gate.wait_until_ready(timeout_s=policy["dds_timeout_s"])
        gate.wait_until_arms_ready(timeout_s=policy["state_timeout_s"])
    finally:
        gate.close()
    LOGGER.info("Checking local-controller pc_control mode (query only)")
    client = hardware.LocalControllerControlClient()
    try:
        mode = client.query_mode(timeout_s=policy["handoff_timeout_s"])
        if client.api_control_may_be_claimed or mode.get("mode") != "pc_control":
            raise RuntimeError("Select pc_control on the robot before executing calibration")
    finally:
        client.close()
    old_log = os.environ.get("STARK_DDS_BRIDGE_LOG")
    robot = None
    try:
        os.environ["STARK_DDS_BRIDGE_LOG"] = str(bridge_log.resolve())
        monitor = hardware.BridgeHandoffMonitor(bridge_log)
        robot = robot_factory(file_path=str(config_path), network_interface=interface)
        expected = {"left_arm", "right_arm"}
        if set(robot.controllers) != expected:
            raise RuntimeError("SDK controller registration must contain exactly both arms")
        for name, config in request["effective_config"]["controllers"].items():
            controller = robot.get_controller(name)
            for getter, key in (("get_kp_gains", "kp_default"), ("get_kd_gains", "kd_default")):
                if not np.array_equal(vector(getattr(controller, getter)(), key), config[key]):
                    raise RuntimeError(f"{name} runtime {key} differs from configuration")
        session = DualArmSession(robot, request)
        session.wait_fresh()
        LOGGER.info("Waiting for bridge firmware Hold handoff")
        monitor.wait_until_ready(timeout_s=policy["handoff_timeout_s"])
        hardware.verify_post_handoff_arm_drives(
            interface, timeout_s=policy["state_timeout_s"], stable_s=policy["drive_stable_s"]
        )
        session.capture_hold()
        LOGGER.info("Both arms ready; inactive arm will hold its observed startup position")
        yield session
    finally:
        try:
            if robot is not None:
                handlers = {sig: signal.getsignal(sig) for sig in (signal.SIGINT, signal.SIGTERM)}
                try:
                    for sig in handlers:
                        signal.signal(sig, signal.SIG_IGN)
                    robot.close()
                finally:
                    for sig, handler in handlers.items():
                        signal.signal(sig, handler)
        finally:
            if old_log is None:
                os.environ.pop("STARK_DDS_BRIDGE_LOG", None)
            else:
                os.environ["STARK_DDS_BRIDGE_LOG"] = old_log
