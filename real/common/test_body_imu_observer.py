"""Body IMU tests with in-memory DDS; no waist feedback or network writers."""

from pathlib import Path
import sys

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

import json
import unittest
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
from real.common.body_imu_observer import BodyImuObserver, decode_body_imu_sample
from real.common.replay import SDK_ROOT
from real.common.motion import sdk_urdf_path

ROOT = Path(__file__).resolve().parent
URDF = sdk_urdf_path(
    json.loads(
        (
            ROOT.parents[1]
            / "output/sim/Wrist_calibration/artifacts/calibration_motion/trajectory.json"
        ).read_text()
    )["source_urdf"],
    SDK_ROOT,
)


def sample():
    imu = SimpleNamespace(
        quaternion=[1, 0, 0, 0],
        gyroscope=[180, 0, 0],
        rpy=[0, 90, 0],
        accelerometer=[0, 0, 9.81],
        temperature=25,
    )
    return SimpleNamespace(tick=123, imu_state=[imu, imu])


class BodyImuObserverTests(unittest.TestCase):
    def test_decoder_uses_only_body_imu_and_converts_units(self):
        imu = decode_body_imu_sample(sample())
        self.assertAlmostEqual(imu[4], np.pi)
        self.assertAlmostEqual(imu[11], np.pi / 2)
        wire = sample()
        wire.imu_state = []
        with self.assertRaisesRegex(ValueError, "body IMU 1"):
            decode_body_imu_sample(wire)

    def test_missing_waist_feedback_does_not_block_body_imu(self):
        wire = sample()
        self.assertFalse(hasattr(wire, "motor_state"))
        observer, closed = self.run_receiver(wire)
        try:
            observer.wait_ready(timeout_s=1)
            np.testing.assert_allclose(observer.gravity(), [9.81, 0, 0], atol=1e-8)
        finally:
            observer.close()
        self.assertEqual(closed, [True])

    def run_receiver(self, wire, **options):
        closed = []
        samples = [wire]

        class Connection:
            def __init__(self, config):
                self.participant = object()

            def close(self):
                closed.append(True)

        class Reader:
            def __init__(self, *args, **kwargs):
                pass

            def take(self, N):
                return [samples.pop()] if samples else []

        # No Publisher, DataWriter or control API is available in these modules.
        modules = {
            "cyclonedds.core": SimpleNamespace(
                DDSException=RuntimeError,
                Qos=lambda *a: None,
                Policy=SimpleNamespace(
                    Reliability=SimpleNamespace(BestEffort=1),
                    Durability=SimpleNamespace(Volatile=1),
                    History=SimpleNamespace(KeepLast=lambda n: n),
                ),
            ),
            "cyclonedds.sub": SimpleNamespace(
                DataReader=Reader, Subscriber=lambda *a: None
            ),
            "cyclonedds.topic": SimpleNamespace(Topic=lambda *a, **k: None),
            "dds_msg": SimpleNamespace(LowState_=object),
            "stark_sdk_py.dds": SimpleNamespace(
                DdsConfig=lambda *a: None, DdsConnection=Connection
            ),
        }
        with patch.dict(sys.modules, modules):
            observer = BodyImuObserver("fake_no_network", URDF, **options)
        return observer, closed

    def test_fixed_left_arm_reads_only_its_seven_positions(self):
        wire = sample()
        # Waist/base/right motor objects expose no fields to this observer.
        wire.motor_state = (
            [object()] * 12
            + [SimpleNamespace(q=0.0) for _ in range(7)]
            + [object()] * 16
        )
        observer, closed = self.run_receiver(wire, fixed_left_q=np.zeros(7))
        try:
            observer.wait_ready(timeout_s=1)
            np.testing.assert_array_equal(observer.fixed_left_positions(), np.zeros(7))
        finally:
            observer.close()
        self.assertEqual(closed, [True])

    def test_fixed_left_arm_drift_and_nonfinite_feedback_stop_observer(self):
        for bad in (0.031, float("nan")):
            wire = sample()
            wire.motor_state = [object()] * 12 + [
                SimpleNamespace(q=bad) for _ in range(7)
            ]
            observer, _ = self.run_receiver(wire, fixed_left_q=np.zeros(7))
            try:
                with self.assertRaisesRegex(RuntimeError, "left arm"):
                    observer.wait_ready(timeout_s=1)
            finally:
                observer.close()

    def test_read_only_receiver_gravity_freshness_and_close(self):
        observer, closed = self.run_receiver(sample())
        try:
            observer.wait_ready(timeout_s=1)
            # URDF imu_body_joint: RPY(-pi/2, 0, pi/2). World -Z in
            # an identity IMU attitude becomes body-face +X.
            np.testing.assert_allclose(observer.gravity(), [9.81, 0, 0], atol=1e-8)
            timestamp = observer._snapshot[0] / 1e9
            with (
                patch(
                    "real.common.body_imu_observer.time.monotonic",
                    return_value=timestamp + 0.6,
                ),
                self.assertRaisesRegex(RuntimeError, "stale"),
            ):
                observer.gravity()
        finally:
            observer.close()
        self.assertEqual(closed, [True])
        self.assertFalse(observer._thread.is_alive())

    def test_bad_body_imu_stops_observer_instead_of_using_fixed_gravity(self):
        bad = sample()
        bad.imu_state[1].quaternion = [0, 0, 0, 0]
        observer, closed = self.run_receiver(bad)
        try:
            with self.assertRaisesRegex(RuntimeError, "observer failed"):
                observer.wait_ready(timeout_s=1)
        finally:
            observer.close()
        self.assertEqual(closed, [True])


if __name__ == "__main__":
    unittest.main()
