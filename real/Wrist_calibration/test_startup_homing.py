"""Measured-start homing tests, using recorded angles and offline models only."""

from pathlib import Path
import sys

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

import json
import tempfile
import unittest
from dataclasses import replace

import numpy as np
from real.Wrist_calibration.sim_to_real_plan import prepare_plan, MAX_ACCELERATION, MAX_VELOCITY
from real.Wrist_calibration import sim_to_real
from real.common.motion import (
    prepare_homing,
)
from real.Wrist_calibration.startup_homing import preflight_homing

RECORDED_START = np.array([
    -0.954633057, -0.142536536, -0.659345448, 0.803373396,
    -0.749843419, 0.433288753, 0.072706826,
    0.005341797, -0.001946246, 0.007220986, 0.005010397,
    -0.003286126, 0.000177452, 0.004037784,
])


class HomingTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.plan = prepare_plan(
            sim_to_real.SIM_PLAN, sim_to_real.HERE / "robot_config.json", sim_to_real.SDK_ROOT
        )

    def test_measured_start_has_continuous_endpoints_and_bounded_derivatives(self):
        for speed in (0.25, 0.5, 1.0):
            with self.subTest(speed=speed):
                segment = prepare_homing(replace(self.plan, speed=speed), RECORDED_START)
                np.testing.assert_array_equal(segment.sample(0)[0], RECORDED_START)
                np.testing.assert_allclose(segment.sample(segment.move_s)[0], np.zeros(14), atol=1e-14)
                for t in (0, segment.move_s):
                    np.testing.assert_array_equal(segment.sample(t)[1:], np.zeros((2, 14)))
                for t in np.linspace(0, segment.move_s, 201):
                    _, dq, ddq = segment.sample(t)
                    self.assertLessEqual(np.max(np.abs(dq)), MAX_VELOCITY * speed + 1e-12)
                    self.assertLessEqual(np.max(np.abs(ddq)), MAX_ACCELERATION * speed**2 + 1e-12)
                self.assertFalse(segment.origin.flags.writeable)
                self.assertFalse(segment.target.flags.writeable)
        self.assertGreater(prepare_homing(self.plan, RECORDED_START).move_s, 10.0)

    def test_invalid_start_is_rejected_before_preflight_or_motion(self):
        for q in (np.zeros(13), np.zeros(15), np.full(14, np.nan), np.full(14, np.inf), np.full(14, 100.0)):
            with self.subTest(q=q), self.assertRaises(ValueError):
                prepare_homing(self.plan, q)

    def test_recorded_start_passes_collision_and_board_preflight(self):
        with tempfile.TemporaryDirectory() as temp:
            output = Path(temp)
            segment = prepare_homing(self.plan, RECORDED_START)
            report = preflight_homing(self.plan, segment, output)
            self.assertTrue(report["passed"])
            self.assertGreater(report["sampled_configurations"], 90)
            self.assertGreaterEqual(report["minimum_board_clearance_m"], 0.02)
            self.assertEqual(report["origin_rad"], RECORDED_START.tolist())
            saved = json.loads((output / "startup_homing.json").read_text())
            self.assertTrue(saved["passed"])
            self.assertEqual(saved["origin_rad"], RECORDED_START.tolist())

    def test_colliding_start_is_not_accepted_as_a_new_baseline(self):
        q = np.zeros(14)
        q[:7] = [-0.215125778, 0.505309197, -1.712168756, -1.142087321, 1.244935931, 0.472605287, 0.274907030]
        with tempfile.TemporaryDirectory() as temp:
            output = Path(temp)
            with self.assertRaisesRegex(RuntimeError, "preflight failed"):
                preflight_homing(self.plan, prepare_homing(self.plan, q), output)
            report = json.loads((output / "startup_homing.json").read_text())
            self.assertFalse(report["passed"])
            self.assertEqual(report["violations"][0]["check"], "collision")

    def test_speed_cap_and_source_identity_are_checked_before_geometry(self):
        segment = prepare_homing(self.plan, RECORDED_START)
        with tempfile.TemporaryDirectory() as temp:
            with self.assertRaisesRegex(ValueError, "speed/acceleration"):
                preflight_homing(self.plan, replace(segment, move_s=0.1), Path(temp))
            bad = replace(self.plan, fingerprints={**self.plan.fingerprints, "urdf": "changed"})
            with self.assertRaisesRegex(ValueError, "model differs"):
                preflight_homing(bad, segment, Path(temp))


if __name__ == "__main__":
    unittest.main()
