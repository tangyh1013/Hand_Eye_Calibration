"""Read waist pose and body IMU from LowState; never construct a DDS writer."""

import struct
import threading
import time
from types import SimpleNamespace

import numpy as np

from sim_to_real_plan import GripperKinematics
from sim_to_real_runtime import STALE_S


def decode_waist_sample(sample, received_ns):
    """Use the same motor indices, torque encoding and IMU units as the SDK."""
    if len(sample.motor_state) < 12 or len(sample.imu_state) < 2:
        raise ValueError("LowState must contain waist motors 8..11 and body IMU 1")
    motors = sample.motor_state[8:12]
    values = {
        "position": np.array([m.q for m in motors], dtype=float),
        "velocity": np.array([m.dq for m in motors], dtype=float),
        "torque": np.array(
            [struct.unpack("<f", struct.pack("<I", m.reserve[0]))[0] for m in motors]
        ),
        "temperature": np.array([m.temperature for m in motors]),
        "motor_status": np.array([m.motorstate for m in motors], dtype=np.uint32),
    }
    if any(not np.isfinite(v).all() for v in values.values()):
        raise ValueError("Non-finite waist feedback")
    for value in values.values():
        value.setflags(write=False)
    state = SimpleNamespace(
        **values,
        tick=int(sample.tick),
        sample_tick=int(sample.tick),
        published_monotonic_ns=received_ns,
    )
    imu = sample.imu_state[1]
    wire_si = (
        *imu.quaternion,
        *np.deg2rad(imu.gyroscope),
        *imu.accelerometer,
        *np.deg2rad(imu.rpy),
        float(imu.temperature),
    )
    return state, wire_si


class WaistObserver:
    def __init__(self, network_interface, urdf):
        # Imported only by the explicit real path. Offline conversion has no DDS.
        from cyclonedds.core import Policy, Qos
        from cyclonedds.sub import DataReader, Subscriber
        from cyclonedds.topic import Topic
        from dds_msg import LowState_
        from stark_sdk_py.dds import DdsConfig, DdsConnection
        from stark_sdk_py.control.shm.domain import ImuEstimator, ImuState

        self._imu_type = ImuState
        fk = GripperKinematics(urdf)
        rotation = (
            fk.transform("body_face", {})[:3, :3].T
            @ fk.transform("body_imu_link", {})[:3, :3]
        )
        self._imu = ImuEstimator(rotation)
        self._snapshot = None
        self._error = None
        self._stop = threading.Event()
        self._ready = threading.Event()
        self._thread = None
        self._connection = DdsConnection(DdsConfig(network_interface))
        try:
            qos = Qos(
                Policy.Reliability.BestEffort,
                Policy.Durability.Volatile,
                Policy.History.KeepLast(1),
            )
            participant = self._connection.participant
            self._reader = DataReader(
                Subscriber(participant),
                Topic(participant, "rt/lowstate", LowState_, qos=qos),
                qos=qos,
            )
            self._thread = threading.Thread(
                target=self._receive, name="waist-read-only", daemon=True
            )
            self._thread.start()
        except BaseException:
            self._connection.close()
            raise

    def _receive(self):
        last_tick = None
        try:
            while not self._stop.is_set():
                for sample in self._reader.take(N=1):
                    if (
                        sample is None
                        or int(sample.tick) <= 0
                        or int(sample.tick) == last_tick
                    ):
                        continue
                    state, imu = decode_waist_sample(sample, time.monotonic_ns())
                    self._imu.update(
                        self._imu_type.from_wire_values(imu),
                        sampled_at_ns=state.published_monotonic_ns,
                    )
                    gravity = self._imu.gravity()
                    if gravity is None:
                        raise ValueError("Body IMU gravity is unavailable")
                    gravity.setflags(write=False)
                    self._snapshot = (state, gravity)
                    last_tick = state.tick
                    self._ready.set()
                self._stop.wait(0.01)
        except BaseException as exc:
            self._error = exc
            self._ready.set()

    def wait_ready(self, timeout_s=5):
        if not self._ready.wait(timeout_s):
            raise TimeoutError("Read-only waist feedback/body IMU did not arrive")
        self.get_state()

    def _read(self):
        if self._error is not None:
            raise RuntimeError("Read-only waist observer failed") from self._error
        snapshot = self._snapshot
        if snapshot is None:
            raise RuntimeError("Read-only waist observer is not ready")
        age = time.monotonic() - snapshot[0].published_monotonic_ns / 1e9
        if not 0 <= age <= STALE_S:
            raise RuntimeError("Read-only waist/body IMU feedback is stale")
        return snapshot

    def get_state(self):
        return self._read()[0]

    def gravity(self):
        return self._read()[1].copy()

    def close(self):
        self._stop.set()
        if self._thread is not None:
            self._thread.join(timeout=2)
            if self._thread.is_alive():
                raise TimeoutError("Read-only waist receiver did not stop")
        self._connection.close()
