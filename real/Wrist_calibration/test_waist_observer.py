"""LowState decoder/receiver tests with in-memory DDS; no real network objects."""

import json
from pathlib import Path
import struct
import sys
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np

from waist_observer import WaistObserver, decode_waist_sample

ROOT = Path(__file__).resolve().parent
URDF = Path(
    json.loads(
        (
            ROOT.parents[1]
            / "sim/Wrist_calibration/artifacts/calibration_motion/trajectory.json"
        ).read_text()
    )["source_urdf"]
)


def sample():
    torque_bits = struct.unpack("<I", struct.pack("<f", 2.5))[0]
    motors = [
        SimpleNamespace(
            q=float(i),
            dq=0.0,
            reserve=[torque_bits],
            temperature=[30, 31],
            motorstate=0x40,
        )
        for i in range(26)
    ]
    imu = SimpleNamespace(
        quaternion=[1, 0, 0, 0],
        gyroscope=[180, 0, 0],
        rpy=[0, 90, 0],
        accelerometer=[0, 0, 9.81],
        temperature=25,
    )
    return SimpleNamespace(tick=123, motor_state=motors, imu_state=[imu, imu])


class WaistObserverTests(unittest.TestCase):
    def test_decoder_motor_mapping_torque_and_si_imu_units(self):
        state, imu = decode_waist_sample(sample(), 123456)
        np.testing.assert_allclose(state.position, [8, 9, 10, 11])
        np.testing.assert_allclose(state.torque, [2.5] * 4)
        self.assertEqual(state.published_monotonic_ns, 123456)
        self.assertEqual(state.sample_tick, 123)
        self.assertAlmostEqual(imu[4], np.pi)
        self.assertAlmostEqual(imu[11], np.pi / 2)
        self.assertFalse(state.position.flags.writeable)
        bad = sample()
        bad.motor_state[8].q = np.nan
        with self.assertRaises(ValueError):
            decode_waist_sample(bad, 1)

    def run_receiver(self, wire):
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
            observer = WaistObserver("fake_no_network", URDF)
        return observer, closed

    def test_read_only_receiver_gravity_freshness_and_close(self):
        observer, closed = self.run_receiver(sample())
        try:
            observer.wait_ready(timeout_s=1)
            self.assertEqual(observer.get_state().tick, 123)
            # URDF imu_body_joint: RPY(-pi/2, 0, pi/2). World -Z in
            # an identity IMU attitude becomes body-face +X.
            np.testing.assert_allclose(observer.gravity(), [9.81, 0, 0], atol=1e-8)
            timestamp = observer.get_state().published_monotonic_ns / 1e9
            with patch("waist_observer.time.monotonic", return_value=timestamp + 0.6):
                with self.assertRaisesRegex(RuntimeError, "stale"):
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
