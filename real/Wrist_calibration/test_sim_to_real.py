"""Offline tests. No Robot construction or DDS connections are permitted here."""

from pathlib import Path
import sys

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

import copy
from contextlib import nullcontext
from dataclasses import replace
import json
import signal
import tempfile
import time
import unittest
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
from real.Wrist_calibration.sim_to_real_plan import prepare_plan

from real.Wrist_calibration import sim_to_real
from real.common import replay
from real.common.motion import (
    ARM_GROUP_NAMES,
    WAIST_NAMES,
    GripperKinematics,
    Segment,
)
from real.common.runtime import FeedbackGuard, SettledReplay

HERE = Path(__file__).resolve().parent
SIM_PLAN = (
    HERE.parents[1]
    / "sim/Wrist_calibration/artifacts/calibration_motion/trajectory.json"
)
SDK = sim_to_real.SDK_ROOT
CONFIG = HERE / "robot_config.json"


class PlanTests(unittest.TestCase):
    def setUp(self):
        self.source = json.loads(SIM_PLAN.read_text())

    def load(self, source=None, config=None, **options):
        with tempfile.TemporaryDirectory() as temp:
            path = Path(temp) / "trajectory.json"
            path.write_text(json.dumps(self.source if source is None else source))
            config_path = CONFIG
            if config is not None:
                config_path = Path(temp) / "robot.json"
                config_path.write_text(json.dumps(config))
                (Path(temp) / "arms_only_busi.yaml").write_bytes(
                    (HERE / "arms_only_busi.yaml").read_bytes()
                )
            return prepare_plan(path, config_path, SDK, **options)

    def test_relocated_model_uses_selected_sdk_and_preserves_hash(self):
        source = copy.deepcopy(self.source)
        relative = Path(source["source_urdf"].split("/stark_sdk_py/", 1)[1])
        source["source_urdf"] = str(Path("/unavailable/export/stark_sdk_py") / relative)
        plan = self.load(source)
        self.assertEqual(plan.urdf_path, (SDK / relative).resolve())
        self.assertEqual(plan.fingerprints["urdf"], source["source_urdf_sha256"])
        source["source_urdf_sha256"] = "wrong"
        with self.assertRaisesRegex(ValueError, "Simulation model"):
            self.load(source)

    def test_sdk_relative_model_path(self):
        source = copy.deepcopy(self.source)
        relative = Path(source["source_urdf"].split("/stark_sdk_py/", 1)[1])
        source["source_urdf"] = str(relative)
        self.assertEqual(self.load(source).urdf_path, (SDK / relative).resolve())

    def test_actual_plan_maps_all_joints_and_keeps_every_capture(self):
        plan = self.load(speed=0.5)
        expected = sum(v["capture_count"] for v in self.source["statistics"].values())
        self.assertEqual(sum(s.capture is not None for s in plan.segments), expected)
        self.assertEqual(len(plan.segments), len(self.source["segments"]))
        for source, segment in zip(self.source["segments"], plan.segments):
            np.testing.assert_array_equal(segment.target, source["target_qpos"])
            self.assertAlmostEqual(segment.move_s, source["move_s"] * 2)
            self.assertEqual(segment.hold_s, source["hold_s"])
        self.assertFalse(plan.export()["hardware_validated"])
        self.assertAlmostEqual(
            np.rad2deg(plan.export()["settled_position_tolerance_rad"]), 20.0
        )
        self.assertEqual(plan.export()["required_fixed_board"], self.source["board"])

    def test_right_only_starts_and_finishes_with_both_arms_zero(self):
        plan = self.load(side="right")
        self.assertEqual(
            len(plan.segments),
            sum(s["side"] == "right" for s in self.source["segments"]),
        )
        self.assertEqual(
            sum(s.capture is not None for s in plan.segments),
            self.source["statistics"]["right"]["capture_count"],
        )
        np.testing.assert_array_equal(plan.segments[0].origin, np.zeros(14))
        np.testing.assert_array_equal(plan.segments[-1].target, np.zeros(14))

    def test_invalid_speed_rejected(self):
        for value in (0, -1, 1.1, float("nan"), float("inf")):
            with self.subTest(value=value), self.assertRaises(ValueError):
                self.load(speed=value)

    def test_rejects_bad_commands_and_model_identity(self):
        mutations = [
            lambda p: p["segments"][0]["target_qpos"].pop(),
            lambda p: p["segments"][0]["target_qpos"].__setitem__(0, float("nan")),
            lambda p: p["segments"][0]["target_qpos"].__setitem__(0, 20),
            lambda p: p["segments"][1].__setitem__("move_s", 0.01),
            lambda p: p.__setitem__("source_urdf_sha256", "wrong"),
            lambda p: p["segments"][0]["target_qpos"].__setitem__(7, 0.1),
        ]
        for mutate in mutations:
            source = copy.deepcopy(self.source)
            mutate(source)
            with self.subTest(mutation=mutate), self.assertRaises(ValueError):
                self.load(source)

    def test_v2_sdk_torque_limits_are_accepted_for_both_arms(self):
        config = json.loads(CONFIG.read_text())
        peak = [67.0, 67.0, 67.0, 24.0, 19.0, 19.0, 19.0]
        rated = [48.0, 48.0, 48.0, 9.5, 7.7, 7.7, 7.7]
        for group in ARM_GROUP_NAMES:
            config["controllers"][group]["torque_max_limit"] = peak.copy()
            config["controllers"][group]["torque_rated_limit"] = rated.copy()
        plan = self.load(config=config)
        for group in ARM_GROUP_NAMES:
            np.testing.assert_array_equal(plan.torque_limits[group], peak)

    def test_torque_configuration_outside_sdk_bounds_is_rejected(self):
        for group in ARM_GROUP_NAMES:
            for field in ("torque_max_limit", "torque_rated_limit"):
                for index in range(7):
                    config = json.loads(CONFIG.read_text())
                    config["controllers"][group][field][index] += 0.001
                    with self.subTest(group=group, field=field, index=index):
                        with self.assertRaisesRegex(ValueError, "torque limits"):
                            self.load(config=config)

    def test_aging_torque_overrides_are_rejected(self):
        config = json.loads(CONFIG.read_text())
        config["controllers"]["left_arm"]["torque_max_limit"][0] = 6779999977.0
        with self.assertRaises(ValueError):
            self.load(config=config)

    def test_waist_controller_is_rejected_and_export_is_arms_only(self):
        config = json.loads(CONFIG.read_text())
        config["controllers"]["waist"] = {"type": "advanced_waist"}
        with self.assertRaisesRegex(ValueError, "Only left_arm"):
            self.load(config=config)
        exported = self.load().export()
        self.assertEqual(exported["controlled_groups"], ["left_arm", "right_arm"])
        self.assertEqual(exported["read_only_groups"], [])
        self.assertEqual(exported["read_only_inputs"], ["body_imu"])
        self.assertFalse(exported["waist_feedback_used"])
        self.assertEqual(exported["assumed_fixed_waist_pose2_rad"], [0.6, -0.7, 0, 0])

    def test_superseded_unconstrained_plan_is_rejected(self):
        source = copy.deepcopy(self.source)
        del source["geometry_revision"]
        with self.assertRaisesRegex(ValueError, "Obsolete"):
            self.load(source)

    def test_downward_pose_cannot_pass_by_claiming_new_revision(self):
        source = copy.deepcopy(self.source)
        source["segments"][0]["target_qpos"][:7] = [
            -0.2209575872,
            0.2983036630,
            -0.7865422502,
            0.8302268808,
            -0.6616661768,
            -0.0936423470,
            0.1468816671,
        ]
        source["segments"][0]["move_s"] = 30
        source["segments"][1]["move_s"] = 30
        with self.assertRaisesRegex(ValueError, "not facing"):
            self.load(source)

    def test_joint_order_is_mapped_by_name(self):
        source = copy.deepcopy(self.source)
        permutation = list(reversed(range(14)))
        source["joint_names"] = [source["joint_names"][i] for i in permutation]
        source["initial_qpos"] = [source["initial_qpos"][i] for i in permutation]
        for segment in source["segments"]:
            segment["target_qpos"] = [segment["target_qpos"][i] for i in permutation]
        plan = self.load(source)
        for actual, expected in zip(
            plan.segments, self.source["segments"], strict=True
        ):
            np.testing.assert_array_equal(actual.target, expected["target_qpos"])


class FeedbackFixtures:
    @classmethod
    def setUpClass(cls):
        cls.plan = prepare_plan(SIM_PLAN, CONFIG, SDK)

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


class RuntimeTests(FeedbackFixtures, unittest.TestCase):
    def test_arms_only_feedback_requires_no_waist(self):
        states = self.states()
        self.assertEqual(set(states), set(ARM_GROUP_NAMES))
        guard = FeedbackGuard(self.plan)
        self.assertTrue(guard.start_ready(states))
        guard.check(states, 10, np.zeros(14))

    def test_start_and_runtime_guards(self):
        guard = FeedbackGuard(self.plan)
        states = self.states()
        guard.check(states, 10, np.zeros(14))
        self.assertTrue(guard.start_ready(states))
        for field, value in (
            ("position", float("nan")),
            ("velocity", float("inf")),
            ("torque", 100.0),
            ("motor_status", 0x08),
            ("temperature", 80),
        ):
            bad = self.states()
            getattr(bad["left_arm"], field).flat[0] = value
            with (
                self.subTest(field=field),
                self.assertRaises((ValueError, RuntimeError)),
            ):
                FeedbackGuard(self.plan).check(bad, 10, np.zeros(14))
        with self.assertRaises(RuntimeError):
            guard.check(states, 10.6, np.zeros(14))
        states = self.states()
        states["left_arm"].position[0] += 0.04
        self.assertTrue(guard.start_ready(states))
        states["left_arm"].velocity[0] = 0.04
        self.assertFalse(guard.start_ready(states))

    def test_runtime_peak_torque_trip_remains_active_for_every_arm_joint(self):
        for group in ARM_GROUP_NAMES:
            for index, limit in enumerate(self.plan.torque_limits[group]):
                for sign in (-1, 1):
                    with self.subTest(group=group, index=index, sign=sign):
                        states = self.states()
                        states[group].torque[index] = sign * limit
                        FeedbackGuard(self.plan).check(states, 10, np.zeros(14))
                        states[group].torque[index] = sign * (limit + 0.001)
                        with self.assertRaisesRegex(RuntimeError, "peak limit"):
                            FeedbackGuard(self.plan).check(states, 10, np.zeros(14))

    def test_tracking_error_reports_joint_and_measured_values(self):
        states = self.states()
        states["right_arm"].position[3] = 0.11
        with self.assertRaisesRegex(
            RuntimeError,
            "arm_j4_r, desired_q_rad=0.000000, observed_q_rad=0.110000, error_rad=0.110000",
        ):
            FeedbackGuard(self.plan).check(states, 10, np.zeros(14))

    def test_tick_frozen_even_with_updated_publication_is_rejected(self):
        guard = FeedbackGuard(self.plan)
        guard.check(self.states(10), 10, np.zeros(14))
        with self.assertRaises(RuntimeError):
            guard.check(self.states(10.6), 10.6, np.zeros(14))

    def runner(self):
        target = np.zeros(14)
        target[0] = 0.01
        segment = Segment(np.zeros(14), target, 0.1, 1.0, "left", {"id": "left_001"})
        return SettledReplay((segment,)), target

    def test_stationary_encoder_positions_settle_despite_noisy_wire_velocity(self):
        runner, target = self.runner()
        raw_velocity = np.zeros(14)
        raw_velocity[5] = 0.046536
        event = None
        for elapsed in np.arange(0, 1.2, 0.005):
            event = runner.step(float(elapsed), target, raw_velocity)[3]
            if event:
                break
        self.assertTrue(runner.done)
        self.assertEqual(event["id"], "left_001")
        np.testing.assert_array_equal(event["settled_position_velocity_rad_s"], np.zeros(14))

    def test_real_encoder_motion_cannot_settle_with_zero_wire_velocity(self):
        runner, target = self.runner()
        with self.assertRaises(TimeoutError):
            for elapsed in np.arange(0, 6.2, 0.005):
                observed = target.copy()
                observed[0] += 0.003 * np.sin(2 * np.pi * 4 * elapsed)
                event = runner.step(float(elapsed), observed, np.zeros(14))[3]
                self.assertIsNone(event)

    def test_capture_waits_for_one_continuous_second_of_stability(self):
        runner, target = self.runner()
        for t in (0.0, 0.1, 0.5):
            self.assertIsNone(runner.step(t, target, np.zeros(14))[3])
        moving = np.zeros(14)
        moving[0] = 0.2
        observed = target.copy()
        observed[0] += 0.019
        self.assertIsNone(runner.step(0.9, observed, moving)[3])
        self.assertIsNone(runner.step(1.0, observed, np.zeros(14))[3])
        self.assertIsNone(runner.step(1.9, observed, np.zeros(14))[3])
        self.assertEqual(runner.step(2.01, observed, np.zeros(14))[3]["id"], "left_001")
        self.assertTrue(runner.done)

    def test_settling_rejects_wrong_length_and_nonfinite_arm_velocity(self):
        for velocity in (np.zeros(13), np.zeros(18), np.full(14, np.nan)):
            with self.subTest(velocity=velocity), self.assertRaises(ValueError):
                runner, target = self.runner()
                runner.step(0.1, target, velocity)

    def test_capture_accepts_stationary_error_up_to_twenty_degrees(self):
        for joint in (5, 12):
            for error_deg in (-20.0, -5.0924, 5.0924, 20.0):
                with self.subTest(joint=joint, error_deg=error_deg):
                    runner, target = self.runner()
                    observed = target.copy()
                    observed[joint] += np.deg2rad(error_deg)
                    for elapsed in (0.0, 0.1, 1.0):
                        self.assertIsNone(runner.step(elapsed, observed, np.zeros(14))[3])
                    event = runner.step(1.1, observed, np.zeros(14))[3]
                    self.assertIsNotNone(event)
                    self.assertEqual(event["id"], "left_001")
                    self.assertTrue(runner.done)

    def test_recorded_wrist_error_passes_capture_and_tracking_checks(self):
        runner, target = self.runner()
        observed = target.copy()
        observed[5] -= 0.088879
        states = self.states()
        states["left_arm"].position = observed[:7].copy()
        states["right_arm"].position = observed[7:].copy()
        states["left_arm"].torque[5] = 17.508
        FeedbackGuard(self.plan).check(states, 10, target)
        for elapsed in (0.0, 0.1, 0.9):
            self.assertIsNone(runner.step(elapsed, observed, np.zeros(14))[3])
        event = runner.step(1.11, observed, np.zeros(14))[3]
        self.assertIsNotNone(event)
        self.assertTrue(runner.done)
        states["left_arm"].position[5] = -0.101
        with self.assertRaisesRegex(RuntimeError, "tracking error"):
            FeedbackGuard(self.plan).check(states, 10, target)

    def test_capture_rejects_error_just_above_twenty_degrees(self):
        for sign in (-1, 1):
            with self.subTest(sign=sign):
                runner, target = self.runner()
                observed = target.copy()
                observed[5] += sign * np.deg2rad(20.001)
                for elapsed in (0.0, 0.1, 1.1):
                    self.assertIsNone(runner.step(elapsed, observed, np.zeros(14))[3])
                with self.assertRaisesRegex(TimeoutError, "arm_j6_l"):
                    runner.step(6.2, observed, np.zeros(14))

    def test_unsettled_pose_times_out_without_capture(self):
        runner, target = self.runner()
        observed = target.copy()
        observed[0] += np.deg2rad(20.1)
        runner.step(0, observed, np.zeros(14))
        with self.assertRaisesRegex(TimeoutError, "arm_j1_l.*position-derived.*raw max speed"):
            runner.step(6.2, observed, np.zeros(14))

    def test_settling_requires_advancing_time_and_a_full_new_dwell(self):
        runner, target = self.runner()
        self.assertIsNone(runner.step(0.1, target, np.zeros(14))[3])
        self.assertIsNone(runner.step(0.2, target, np.zeros(14))[3])
        self.assertIsNone(runner.step(0.2, target, np.zeros(14))[3])
        self.assertIsNone(runner.step(1.2, target, np.zeros(14))[3])
        self.assertEqual(runner.step(2.21, target, np.zeros(14))[3]["id"], "left_001")

    def test_nonfinite_wire_velocity_stops_replay_during_motion(self):
        runner, target = self.runner()
        with self.assertRaises(ValueError):
            runner.step(0.05, target, np.full(14, np.nan))

    def test_analytic_velocity_and_acceleration_match_finite_differences(self):
        segment = self.plan.segments[5]
        t = segment.move_s * 0.37
        eps = 1e-4
        q, dq, ddq = segment.sample(t)
        left = segment.sample(t - eps)
        right = segment.sample(t + eps)
        np.testing.assert_allclose(dq, (right[0] - left[0]) / (2 * eps), atol=1e-8)
        np.testing.assert_allclose(ddq, (right[1] - left[1]) / (2 * eps), atol=1e-8)

    def test_logged_fk_matches_the_mujoco_plan(self):
        source = json.loads(SIM_PLAN.read_text())
        fk = GripperKinematics(self.plan.urdf_path)
        for s in source["segments"][::7]:
            c = s["capture"]
            if c is None:
                continue
            positions = dict(zip(source["joint_names"], s["target_qpos"], strict=True))
            positions.update(zip(WAIST_NAMES, self.plan.waist, strict=True))
            np.testing.assert_allclose(
                fk.transform(c["gripper_frame"], positions),
                c["T_base_gripper_planned"],
                atol=1e-9,
            )

    def test_default_cli_is_offline_and_writes_every_capture_event(self):
        with tempfile.TemporaryDirectory() as temp:
            output = Path(temp) / "run"
            with patch.object(
                sim_to_real,
                "execute",
                side_effect=AssertionError("Hardware path called"),
            ):
                sim_to_real.main(["--output", str(output)])
            events = [
                json.loads(line)
                for line in (output / "capture_events.jsonl").read_text().splitlines()
            ]
            report = json.loads((output / "run_report.json").read_text())
            self.assertTrue(report["completed"])
            startup = json.loads((output / "initial_position_ready.json").read_text())
            self.assertEqual(startup["event"], "initial_position_ready")
            np.testing.assert_array_equal(startup["desired_arm_q_rad"], np.zeros(14))
            self.assertLess(startup["elapsed_s"], min(e["elapsed_s"] for e in events))
            self.assertFalse(report["hardware_commands_enabled"])
            source = json.loads(SIM_PLAN.read_text())
            expected_ids = {
                s["capture"]["id"] for s in source["segments"] if s["capture"]
            }
            self.assertEqual({e["id"] for e in events}, expected_ids)
            self.assertEqual(len(events), len(expected_ids))
            self.assertTrue(all(e["synthetic_feedback"] for e in events))
            planned_captures = {
                s["capture"]["id"]: s["capture"]
                for s in source["segments"] if s["capture"]
            }
            for event in events:
                self.assertEqual(set(event["observed"]), set(ARM_GROUP_NAMES))
                self.assertNotIn("observed_T_base_gripper", event)
                self.assertEqual(event["assumed_fixed_waist_pose2_rad"], [0.6, -0.7, 0, 0])
                np.testing.assert_allclose(
                    event["T_base_gripper_assuming_locked_waist"],
                    planned_captures[event["id"]]["T_base_gripper_planned"],
                    atol=1e-9,
                )
            self.assertNotIn("stark_sdk_py.robot", sys.modules)

    def test_log_failure_is_not_reported_as_completion(self):
        original_init = sim_to_real.CaptureWriter.__init__

        def fail_transform(*args):
            raise OSError("simulated log failure")

        def failing_writer(writer, *args, **kwargs):
            original_init(writer, *args, **kwargs)
            writer.kinematics.transform = fail_transform

        with tempfile.TemporaryDirectory() as temp:
            output = Path(temp) / "run"
            with patch.object(
                sim_to_real.CaptureWriter,
                "__init__",
                failing_writer,
            ):
                with self.assertRaises(RuntimeError):
                    sim_to_real.main(["--output", str(output)])
            report = json.loads((output / "run_report.json").read_text())
            self.assertFalse(report["completed"])
            self.assertIn("logging_failure", report)


class HardwareLifecycleTests(FeedbackFixtures, unittest.TestCase):
    """Run the real entry path only with injected in-memory hardware modules."""

    def run_fake(self, failure=None, control_mode="direct", *, source_plan=None):
        history = []
        groups = ARM_GROUP_NAMES if source_plan is None else source_plan.groups
        states = {g: s for g, s in self.states(time.monotonic()).items() if g in groups}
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
                state.tick += 1
                state.published_monotonic_ns = time.monotonic_ns()
                return state

            def set_positions(self, q, *, velocities, accelerations):
                test.assertIn(self.group, groups)
                test.assertEqual(len(q), len(groups[self.group]))
                test.assertTrue(np.isfinite(accelerations).all())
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
                start_telemetry=lambda *a, **k: history.append("telemetry_start"),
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

        writer = SimpleNamespace(error=None, submit=submit)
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

    def test_nonzero_start_preflights_and_returns_to_zero_before_capture(self):
        result, history, records = self.run_fake("nonzero_start")
        self.assertIsInstance(result, dict, result)
        self.assertTrue(result["completed"])
        self.assertLess(history.index("homing_preflight"), history.index("resume"))
        self.assertIn("initial_position_ready", history)
        self.assertEqual(len(records), 1)
        np.testing.assert_array_equal(records[0]["desired_arm_q_rad"], np.zeros(14))

    def test_rejected_homing_path_never_resumes_or_sends(self):
        result, history, records = self.run_fake("preflight_rejected")
        self.assertIsInstance(result, RuntimeError, result)
        self.assertNotIn("resume", history)
        self.assertFalse(any(h.startswith("send_") for h in history))
        self.assertEqual(records, [])
        self.assertIn("close", history)

    def test_homing_must_reach_zero_before_calibration(self):
        result, history, records = self.run_fake("home_unsettled")
        self.assertIsInstance(result, TimeoutError, result)
        self.assertNotIn("initial_position_ready", history)
        self.assertEqual(records, [])

    def test_startup_refreshes_measured_holds_before_any_alignment_motion(self):
        result, history, records = self.run_fake("startup_hold")
        self.assertIsInstance(result, dict, result)
        self.assertTrue(result["completed"])
        self.assertEqual(len(records), 1)
        self.assertGreaterEqual(history.count("send_left_arm"), 400)
        self.assertGreaterEqual(history.count("send_right_arm"), 400)

    def test_startup_transient_waits_with_unchanged_holds_then_completes(self):
        result, history, records = self.run_fake("startup_transient")
        self.assertIsInstance(result, dict, result)
        self.assertTrue(result["completed"])
        self.assertEqual(len(records), 1)
        self.assertGreaterEqual(history.count("send_left_arm"), 401)

    def test_startup_persistent_motion_times_out_without_capture(self):
        result, history, records = self.run_fake("startup_never_settles")
        self.assertIsInstance(result, TimeoutError, result)
        self.assertIn("Startup hold", str(result))
        self.assertEqual(records, [])
        self.assertIn("close", history)

    def test_fault_cleanup_preserves_original_error_without_requesting_faulted_shm(self):
        result, history, records = self.run_fake("drive_fault")
        self.assertIsInstance(result, RuntimeError, result)
        self.assertIn("not OPERATION ENABLED", str(result))
        self.assertNotIn("SHM command channel", str(result))
        self.assertIn("close", history)
        self.assertIn("telemetry_close", history)
        self.assertEqual(records, [])

    def test_success_records_last_capture_and_closes_in_order(self):
        result, history, records = self.run_fake()
        self.assertIsInstance(result, dict, result)
        self.assertTrue(result["completed"])
        self.assertEqual(len(records), 1)
        self.assertLess(history.index("hold"), history.index("resume"))
        self.assertLess(history.index("close"), history.index("telemetry_close"))
        self.assertIn("send_left_arm", history)
        self.assertIn("send_right_arm", history)
        self.assertNotIn("send_waist", history)
        self.assertLess(history.index("close"), history.index("observer_close"))

    def test_fault_interrupt_and_wrong_start_close_without_capture(self):
        for failure in ("drive_fault", "interrupt", "invalid_start", "observer_fault", "imu_start_fault"):
            with self.subTest(failure=failure):
                result, history, records = self.run_fake(failure)
                self.assertIsInstance(result, BaseException)
                self.assertIn("observer_close", history)
                self.assertEqual(records, [])
                if failure in ("invalid_start", "imu_start_fault"):
                    if failure == "imu_start_fault":
                        self.assertNotIn("load", history)
                    else:
                        self.assertIn("close", history)
                    self.assertNotIn("resume", history)
                    self.assertFalse(any(h.startswith("send_") for h in history))
                else:
                    self.assertIn("close", history)
                    self.assertIn("telemetry_close", history)

    def test_invalid_arm_start_is_rejected_without_motion(self):
        result, history, records = self.run_fake("invalid_start")
        self.assertIsInstance(result, RuntimeError)
        self.assertIn("Observed arm position exceeds model limits", str(result))
        self.assertNotIn("resume", history)
        self.assertEqual(records, [])

    def test_automatic_whole_body_handoff_is_not_available(self):
        with self.assertRaises(SystemExit):
            sim_to_real.main(["eth0", "--execute", "--control-mode", "handoff"])


if __name__ == "__main__":
    unittest.main()
