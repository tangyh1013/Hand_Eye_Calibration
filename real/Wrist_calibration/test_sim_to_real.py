"""Offline tests. No Robot construction or DDS connections are permitted here."""

import copy
from contextlib import nullcontext
from dataclasses import replace
import json
import signal
import sys
import tempfile
import time
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np

import sim_to_real
from sim_to_real_plan import (
    ARM_GROUP_NAMES,
    GROUP_NAMES,
    GripperKinematics,
    Segment,
    prepare_plan,
)
from sim_to_real_runtime import FeedbackGuard, SettledReplay

HERE = Path(__file__).resolve().parent
SIM_PLAN = (
    HERE.parents[1]
    / "sim/Wrist_calibration/artifacts/calibration_motion/trajectory.json"
)
SDK = Path("/home/tang/Project/Stark/stark_sdk_py")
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
        self.assertEqual(exported["read_only_groups"], ["waist"])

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
        for group, size in (("left_arm", 7), ("right_arm", 7), ("waist", 4)):
            states[group] = SimpleNamespace(
                position=self.plan.waist.copy() if group == "waist" else np.zeros(size),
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
    def test_locked_waist_may_be_disabled_but_must_not_drift(self):
        states = self.states()
        states["waist"].motor_status[:] = 0x40
        guard = FeedbackGuard(self.plan)
        guard.check(states, 10, np.zeros(14), self.plan.waist)
        guard.check_start(states)
        states["waist"].position[0] += 0.04
        with self.assertRaisesRegex(RuntimeError, "Waist drift"):
            guard.check(states, 10, np.zeros(14), self.plan.waist)

    def test_start_and_runtime_guards(self):
        guard = FeedbackGuard(self.plan)
        states = self.states()
        guard.check(states, 10, np.zeros(14), self.plan.waist)
        guard.check_start(states)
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
                FeedbackGuard(self.plan).check(bad, 10, np.zeros(14), self.plan.waist)
        with self.assertRaises(RuntimeError):
            guard.check(states, 10.6, np.zeros(14), self.plan.waist)
        states = self.states()
        states["waist"].position[0] += 0.04
        with self.assertRaises(RuntimeError):
            guard.check_start(states)

    def test_tick_frozen_even_with_updated_publication_is_rejected(self):
        guard = FeedbackGuard(self.plan)
        guard.check(self.states(10), 10, np.zeros(14), self.plan.waist)
        with self.assertRaises(RuntimeError):
            guard.check(self.states(10.6), 10.6, np.zeros(14), self.plan.waist)

    def runner(self):
        target = np.zeros(14)
        target[0] = 0.01
        segment = Segment(np.zeros(14), target, 0.1, 1.0, "left", {"id": "left_001"})
        return SettledReplay((segment,)), target

    def test_capture_waits_for_one_continuous_second_of_stability(self):
        runner, target = self.runner()
        for t in (0.0, 0.1, 0.5):
            self.assertIsNone(runner.step(t, target, np.zeros(18))[3])
        moving = np.zeros(18)
        moving[0] = 0.2
        self.assertIsNone(runner.step(0.9, target, moving)[3])
        self.assertIsNone(runner.step(1.0, target, np.zeros(18))[3])
        self.assertIsNone(runner.step(1.9, target, np.zeros(18))[3])
        self.assertEqual(runner.step(2.01, target, np.zeros(18))[3]["id"], "left_001")
        self.assertTrue(runner.done)

    def test_unsettled_pose_times_out_without_capture(self):
        runner, target = self.runner()
        runner.step(0, target, np.ones(18))
        with self.assertRaises(TimeoutError):
            runner.step(6.2, target, np.ones(18))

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
            positions.update(zip(GROUP_NAMES["waist"], self.plan.waist, strict=True))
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
            self.assertFalse(report["hardware_commands_enabled"])
            source = json.loads(SIM_PLAN.read_text())
            expected_ids = {
                s["capture"]["id"] for s in source["segments"] if s["capture"]
            }
            self.assertEqual({e["id"] for e in events}, expected_ids)
            self.assertEqual(len(events), len(expected_ids))
            self.assertTrue(all(e["synthetic_feedback"] for e in events))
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

    def run_fake(self, failure=None, control_mode="direct"):
        history = []
        states = self.states(time.monotonic())
        if failure == "start_pose":
            states["waist"].position[0] += 0.2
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
                test.assertIn(self.group, ARM_GROUP_NAMES)
                test.assertEqual(len(q), len(GROUP_NAMES[self.group]))
                test.assertTrue(np.isfinite(accelerations).all())
                states[self.group].position = np.array(q)
                states[self.group].velocity = np.array(velocities)
                history.append("send_" + self.group)

            def set_gravity_source(self, read):
                np.testing.assert_allclose(read(), [0, 0, -9.81])
                history.append("gravity_" + self.group)

        class Observer:
            def __init__(self, interface, urdf):
                history.append("observe_waist")

            def wait_ready(self, **kwargs):
                pass

            def get_state(self):
                if failure == "observer_fault" and "resume" in history:
                    raise RuntimeError("Read-only observer failed")
                state = states["waist"]
                state.tick += 1
                state.published_monotonic_ns = time.monotonic_ns()
                return state

            def gravity(self):
                return np.array([0, 0, -9.81])

            def close(self):
                history.append("observer_close")

        class Robot:
            def __init__(self):
                self.controllers = {g: Controller(g) for g in ARM_GROUP_NAMES}
                self.stopped = False

            @classmethod
            def load_from_config(cls, **kwargs):
                history.append("load")
                config = json.loads(Path(kwargs["file_path"]).read_text())
                test.assertEqual(set(config["controllers"]), set(ARM_GROUP_NAMES))
                robot = cls()
                robot.start()
                return robot

            def start(self):
                test.assertIn("gravity_left_arm", history)
                test.assertIn("gravity_right_arm", history)
                history.append("start")

            def stop(self):
                history.append("hold")

            def resume(self):
                history.append("resume")

            def close(self):
                history.append("close")

            def add_control_loop(self, callback, *controllers, **kwargs):
                self.callback, self.owned = callback, controllers
                test.assertEqual(len(controllers), 2)

            def stop_control_loops(self):
                self.stopped = True

            def run_control_loops(self):
                for i in range(1200):
                    if failure == "interrupt" and i == 20:
                        signal.getsignal(signal.SIGINT)(signal.SIGINT, None)
                    if failure == "drive_fault" and i == 20:
                        states["left_arm"].motor_status[0] = 0x08
                    self.callback(SimpleNamespace(elapsed_s=i * 0.005), *self.owned)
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
            "waist_observer": SimpleNamespace(WaistObserver=Observer),
        }
        segment = Segment(
            np.zeros(14),
            np.zeros(14),
            0.02,
            1.0,
            "left",
            {"id": "last_capture", "use": "fit", "gripper_frame": "arm_link7_l"},
        )
        plan = replace(self.plan, segments=(segment,))
        records = []
        writer = SimpleNamespace(error=None, submit=records.append)
        args = SimpleNamespace(
            eno_root=SDK.parent / "stark_eno_test",
            sdk_root=SDK,
            network_interface="fake_no_network",
            control_mode=control_mode,
        )
        with tempfile.TemporaryDirectory() as temp:
            output = Path(temp)
            sim_to_real.write_run_inputs(plan, output)
            with patch.dict(sys.modules, fake_modules):
                try:
                    result = sim_to_real.execute(plan, args, output, writer)
                except BaseException as exc:
                    result = exc
        return result, history, records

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
        for failure in ("drive_fault", "interrupt", "start_pose", "observer_fault"):
            with self.subTest(failure=failure):
                result, history, records = self.run_fake(failure)
                self.assertIsInstance(result, BaseException)
                self.assertIn("observer_close", history)
                self.assertEqual(records, [])
                if failure == "start_pose":
                    self.assertNotIn("load", history)
                    self.assertNotIn("resume", history)
                    self.assertFalse(any(h.startswith("send_") for h in history))
                else:
                    self.assertIn("close", history)
                    self.assertIn("telemetry_close", history)

    def test_automatic_whole_body_handoff_is_not_available(self):
        with self.assertRaises(SystemExit):
            sim_to_real.main(["eth0", "--execute", "--control-mode", "handoff"])


if __name__ == "__main__":
    unittest.main()
