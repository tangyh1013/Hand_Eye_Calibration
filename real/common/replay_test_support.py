"""In-memory lifecycle harness shared by head and wrist tests; never opens DDS."""

from contextlib import nullcontext
from dataclasses import replace
import json
from pathlib import Path
import signal
import sys
import tempfile
import time
import unittest
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np

from real.common import replay
from real.common.motion import ARM_GROUP_NAMES, Segment

SDK = replay.SDK_ROOT


class FakeHardwareReplay(unittest.TestCase):
    def states(self, now=10.0):
        states = {}
        for group, size in (("left_arm", 7), ("right_arm", 7)):
            states[group] = SimpleNamespace(
                position=np.zeros(size),
                velocity=np.zeros(size),
                torque=np.zeros(size),
                motor_status=np.full(size, 0x27, dtype=np.uint32),
                temperature=np.full((size, 2), 25),
                tick=1,
                published_monotonic_ns=int(now * 1e9),
                sample_tick=100,
            )
        return states

    def run_fake(self, failure=None, control_mode="direct", *, source_plan=None,
                 initial_positions=None, command_log=None, telemetry_log=None,
                 observe_feedback=None):
        history = []
        groups = ARM_GROUP_NAMES if source_plan is None else source_plan.groups
        states = {g: s for g, s in self.states(time.monotonic()).items() if g in groups}
        for group, q in (initial_positions or {}).items():
            states[group].position = np.array(q, dtype=float)
        callback_elapsed = 0.0
        if failure in ("startup_hold", "startup_transient"):
            states["left_arm"].position[0] = 0.02
        entry_positions = {g: state.position.copy() for g, state in states.items()}
        if failure == "invalid_start":
            states["left_arm"].position[0] = -10.0
        if failure == "nonzero_start":
            states["left_arm"].position[:] = [-0.954643, -0.142537, -0.659345, 0.803373, -0.749843, 0.433289, 0.072707]
            entry_positions = {g: state.position.copy() for g, state in states.items()}
        previous_commands = {g: q.copy() for g, q in entry_positions.items()}
        test = self

        class Controller:
            def __init__(self, group):
                self.group = group

            def get_state(self):
                state = states[self.group]
                if failure == "left_hold_drift" and self.group == "left_arm" and "initial_position_ready" in history:
                    state.position[0] = 0.04
                state.tick += 1
                state.published_monotonic_ns = time.monotonic_ns()
                return state

            def set_positions(self, q, *, velocities, accelerations):
                test.assertIn(self.group, groups)
                test.assertEqual(len(q), len(groups[self.group]))
                test.assertTrue(np.isfinite(accelerations).all())
                if command_log is not None:
                    command_log.append({
                        "group": self.group, "homed": "initial_position_ready" in history,
                        "q": np.array(q), "dq": np.array(velocities), "ddq": np.array(accelerations),
                    })
                if failure in ("startup_hold", "startup_transient") and callback_elapsed <= 2.0:
                    np.testing.assert_array_equal(q, entry_positions[self.group])
                if failure == "nonzero_start":
                    test.assertLessEqual(float(np.max(np.abs(q - previous_commands[self.group]))), 0.175 * 0.005 + 1e-9)
                    previous_commands[self.group] = np.array(q)
                    if callback_elapsed <= 2.0:
                        np.testing.assert_array_equal(q, entry_positions[self.group])
                self.read_gravity()
                states[self.group].position = np.array(q)
                if failure == "home_unsettled" and self.group == "left_arm":
                    states[self.group].position[0] += 0.04
                states[self.group].velocity = np.array(velocities)
                history.append("send_" + self.group)

            def set_gravity_source(self, read):
                self.read_gravity = read
                np.testing.assert_allclose(read(), [0, 0, -9.81])
                history.append("gravity_" + self.group)

        class Observer:
            def __init__(self, interface, urdf, *, fixed_left_q=None):
                if tuple(groups) == ("right_arm",):
                    np.testing.assert_array_equal(fixed_left_q, np.zeros(7))
                    history.append("observe_fixed_left")
                else:
                    test.assertIsNone(fixed_left_q)
                history.append("observe_body_imu")

            def wait_ready(self, **kwargs):
                if failure == "imu_start_fault":
                    raise RuntimeError("Body IMU unavailable")

            def gravity(self):
                if failure == "observer_fault" and "resume" in history:
                    raise RuntimeError("Body IMU feedback failed")
                return np.array([0, 0, -9.81])

            def close(self):
                history.append("observer_close")

            def fixed_left_positions(self):
                history.append("read_fixed_left")
                if failure == "left_arm_drift" and callback_elapsed >= 0.1:
                    raise RuntimeError("Read-only left arm departed pose2")
                return np.zeros(7)

        class Robot:
            def __init__(self):
                self.controllers = {g: Controller(g) for g in groups}
                self.stopped = False
                self.faulted = False

            @classmethod
            def load_from_config(cls, **kwargs):
                history.append("load")
                config = json.loads(Path(kwargs["file_path"]).read_text())
                test.assertEqual(set(config["controllers"]), set(groups))
                robot = cls()
                robot.start()
                return robot

            def start(self):
                for group in groups:
                    test.assertIn("gravity_" + group, history)
                history.append("start")

            def stop(self):
                if self.faulted:
                    raise RuntimeError("SHM command channel has faulted")
                history.append("hold")

            def resume(self):
                history.append("resume")

            def close(self):
                history.append("close")

            def add_control_loop(self, callback, *controllers, **kwargs):
                self.callback, self.owned = callback, controllers
                test.assertEqual(tuple(c.group for c in controllers), tuple(groups))

            def stop_control_loops(self):
                self.stopped = True

            def run_control_loops(self):
                nonlocal callback_elapsed
                for i in range(6000):
                    callback_elapsed = i * 0.005
                    if failure == "interrupt" and i == 20:
                        signal.getsignal(signal.SIGINT)(signal.SIGINT, None)
                    if failure == "drive_fault" and i == 20:
                        states["left_arm"].motor_status[0] = 0x08
                    if failure == "startup_transient" and i in (20, 400):
                        states["left_arm"].velocity[5] = 0.04
                    if failure == "startup_never_settles" and i >= 20:
                        states["left_arm"].velocity[5] = 0.04
                    try:
                        self.callback(SimpleNamespace(elapsed_s=i * 0.005), *self.owned)
                    except (RuntimeError, ValueError, TimeoutError):
                        self.faulted = True
                        raise
                    if self.stopped:
                        return
                raise AssertionError("Replay did not terminate")

        class Gate:
            def __init__(self, interface):
                history.append("gate")

            def wait_until_ready(self, **kwargs):
                pass

            def wait_until_arms_ready(self, **kwargs):
                pass

            def close(self):
                history.append("gate_close")

        class GcPause:
            active = False

            def start(self):
                self.active = True

            def restore(self, **kwargs):
                history.append("gc_restore")

        def start_telemetry(*args, **kwargs):
            history.append("telemetry_start")
            if telemetry_log is not None:
                telemetry_log.append(kwargs)

        fake_modules = {
            "_hardware": SimpleNamespace(
                ArmDriveStartupGate=Gate,
                verify_post_handoff_arm_drives=lambda *a, **k: history.append(
                    "drive_check"
                ),
            ),
            "_pose_replay": SimpleNamespace(
                ARM_GROUPS=tuple(ARM_GROUP_NAMES),
                wait_for_fresh_state=lambda *a, **k: history.append("fresh"),
            ),
            "_continuous_replay": SimpleNamespace(
                MotionGcPause=GcPause, timing_policy=lambda *a: None
            ),
            "_run_telemetry": SimpleNamespace(
                start_telemetry=start_telemetry,
                close_run=lambda *a: history.append("telemetry_close"),
            ),
            "stark_telemetry": SimpleNamespace(defer_console=nullcontext),
            "stark_sdk_py": SimpleNamespace(STARK_SDK_PY_ROOT_DIR=str(SDK)),
            "stark_sdk_py.robot": SimpleNamespace(Robot=Robot),
            "real.common.body_imu_observer": SimpleNamespace(BodyImuObserver=Observer),
        }
        segment = Segment(
            np.zeros(14),
            np.zeros(14),
            0.02,
            1.0,
            "left",
            {"id": "last_capture", "use": "fit", "gripper_frame": "arm_link7_l"},
        )
        plan = replace(self.plan, segments=(segment,)) if source_plan is None else source_plan
        records = []
        def submit(record):
            if record.get("event") == "initial_position_ready":
                history.append("initial_position_ready")
            else:
                test.assertIn("initial_position_ready", history)
                records.append(record)

        def preflight(plan, homing, output):
            test.assertIn("hold", history)
            test.assertNotIn("resume", history)
            test.assertFalse(any(h.startswith("send_") for h in history))
            np.testing.assert_array_equal(homing.origin, np.concatenate([states[g].position for g in groups]))
            history.append("homing_preflight")
            if failure == "preflight_rejected":
                raise RuntimeError("Startup return preflight failed: collision")

        writer = SimpleNamespace(error=None, submit=submit, observe_feedback=observe_feedback)
        args = SimpleNamespace(
            eno_root=SDK.parent / "stark_eno_test",
            sdk_root=SDK,
            network_interface="fake_no_network",
            control_mode=control_mode,
        )
        with tempfile.TemporaryDirectory() as temp:
            output = Path(temp)
            replay.write_run_inputs(plan, output)
            with patch.dict(sys.modules, fake_modules):
                try:
                    result = replay.execute(plan, args, output, writer, homing_preflight=preflight)
                except BaseException as exc:
                    result = exc
        return result, history, records

