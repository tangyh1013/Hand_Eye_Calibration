"""Read body IMU and optional fixed left-arm positions; no waist reads or DDS writes."""

import threading
import time

import numpy as np
from .motion import GripperKinematics, HOME_POSITION_TOLERANCE, vector
from .runtime import STALE_S


def decode_body_imu_sample(sample):
    """Convert body IMU 1 to SDK wire values; motor feedback is unused."""
    if len(sample.imu_state) < 2:
        raise ValueError("LowState must contain body IMU 1")
    imu = sample.imu_state[1]
    wire_si = (
        *imu.quaternion,
        *np.deg2rad(imu.gyroscope),
        *imu.accelerometer,
        *np.deg2rad(imu.rpy),
        float(imu.temperature),
    )
    return wire_si


class BodyImuObserver:
    def __init__(self, network_interface, urdf, *, fixed_left_q=None):
        # Imported only by the explicit real path. Offline conversion has no DDS.
        from cyclonedds.core import DDSException, Policy, Qos
        from cyclonedds.sub import DataReader, Subscriber
        from cyclonedds.topic import Topic
        from dds_msg import LowState_
        from stark_sdk_py.control.shm.domain import ImuEstimator, ImuState
        from stark_sdk_py.dds import DdsConfig, DdsConnection

        self._imu_type = ImuState
        self._fixed_left_q = (
            None if fixed_left_q is None else vector(fixed_left_q, 7, "fixed left arm")
        )
        self._dds_error_type = DDSException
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
                target=self._receive, name="body-imu-read-only", daemon=True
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
                    received_ns = time.monotonic_ns()
                    left_q = None
                    if self._fixed_left_q is not None:
                        left_q = vector(
                            [m.q for m in sample.motor_state[12:19]],
                            7,
                            "read-only left arm",
                        )
                        if (
                            np.max(np.abs(left_q - self._fixed_left_q))
                            > HOME_POSITION_TOLERANCE
                        ):
                            raise ValueError(
                                "Read-only left arm departed pose2; no left-arm commands are sent"
                            )
                    imu = decode_body_imu_sample(sample)
                    self._imu.update(
                        self._imu_type.from_wire_values(imu),
                        sampled_at_ns=received_ns,
                    )
                    gravity = self._imu.gravity()
                    if gravity is None:
                        raise ValueError("Body IMU gravity is unavailable")
                    gravity.setflags(write=False)
                    self._snapshot = (received_ns, gravity, left_q)
                    last_tick = int(sample.tick)
                    self._ready.set()
                self._stop.wait(0.01)
        except (self._dds_error_type, ValueError, RuntimeError) as exc:
            self._error = exc
            self._ready.set()

    def wait_ready(self, timeout_s=5):
        if not self._ready.wait(timeout_s):
            raise TimeoutError("Body IMU feedback did not arrive")
        self.gravity()

    def _read(self):
        if self._error is not None:
            raise RuntimeError(
                f"Body IMU observer failed: {self._error}"
            ) from self._error
        snapshot = self._snapshot
        if snapshot is None:
            raise RuntimeError("Body IMU observer is not ready")
        age = time.monotonic() - snapshot[0] / 1e9
        if not 0 <= age <= STALE_S:
            raise RuntimeError("Body IMU feedback is stale")
        return snapshot

    def gravity(self):
        return self._read()[1].copy()

    def fixed_left_positions(self):
        positions = self._read()[2]
        if positions is None:
            raise RuntimeError("Fixed left-arm observation was not configured")
        return positions.copy()

    def close(self):
        self._stop.set()
        if self._thread is not None:
            self._thread.join(timeout=2)
            if self._thread.is_alive():
                raise TimeoutError("Body IMU receiver did not stop")
        self._connection.close()
