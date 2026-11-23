"""Offline tests. No Robot construction or DDS connections are permitted here."""

import copy
import json
import tempfile
import unittest
from pathlib import Path

import numpy as np

from sim_to_real_plan import prepare_plan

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
            return prepare_plan(path, config_path, SDK, **options)

    def test_actual_plan_maps_all_joints_and_keeps_108_captures(self):
        plan = self.load(speed=0.5)
        self.assertEqual(sum(s.capture is not None for s in plan.segments), 108)
        self.assertEqual(len(plan.segments), 110)
        for source, segment in zip(self.source["segments"], plan.segments):
            np.testing.assert_array_equal(segment.target, source["target_qpos"])
            self.assertAlmostEqual(segment.move_s, source["move_s"] * 2)
            self.assertEqual(segment.hold_s, source["hold_s"])
        self.assertFalse(plan.export()["hardware_validated"])

    def test_right_only_starts_and_finishes_with_both_arms_zero(self):
        plan = self.load(side="right")
        self.assertEqual(len(plan.segments), 55)
        self.assertEqual(sum(s.capture is not None for s in plan.segments), 54)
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
            lambda p: p["segments"][0].__setitem__("move_s", 0.01),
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


if __name__ == "__main__":
    unittest.main()
