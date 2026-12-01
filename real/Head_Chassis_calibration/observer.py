"""Read-only base/arm interlock; this module never creates a command publisher."""

import threading
import time
import numpy as np

from real.common.motion import vector


class FixedBodyGuard:
    def __init__(self):
        self.base = None

    def check(self, sample, now_ns):
        if not 0 <= now_ns - sample["received_monotonic_ns"] <= 500_000_000:
            raise RuntimeError("Read-only base/arm feedback is stale")
        base = vector(sample["base_position_rad"], 8, "base feedback")
        arms = vector(sample["arm_position_rad"], 14, "fixed arm feedback")
        if np.max(np.abs(arms)) > 0.03:
            raise RuntimeError(
                "Both arms must remain in pose2; no arm commands are sent"
            )
        if self.base is None:
            self.base = base.copy()
        if np.max(np.abs(base - self.base)) > 0.02:
            raise RuntimeError(
                "Base wheel/steering encoder motion detected; aborting waist trajectory"
            )


class FixedBodyObserver:
    def __init__(self, network_interface, *, guard=None):
        from cyclonedds.core import Policy, Qos
        from cyclonedds.sub import DataReader, Subscriber
        from cyclonedds.topic import Topic
        from dds_msg import LowState_
        from stark_sdk_py.dds import DdsConfig, DdsConnection

        self.stop = threading.Event()
        self.ready = threading.Event()
        self.error = None
        self.latest = None
        self.guard = guard if guard is not None else FixedBodyGuard()
        self.thread = None
        self.connection = DdsConnection(DdsConfig(network_interface))
        try:
            qos = Qos(
                Policy.Reliability.BestEffort,
                Policy.Durability.Volatile,
                Policy.History.KeepLast(1),
            )
            self.reader = DataReader(
                Subscriber(self.connection.participant),
                Topic(self.connection.participant, "rt/lowstate", LowState_, qos=qos),
                qos=qos,
            )
            self.thread = threading.Thread(
                target=self._receive, daemon=True, name="fixed-base-arms-read-only"
            )
            self.thread.start()
        except BaseException:
            self.connection.close()
            raise

    def _receive(self):
        previous = None
        try:
            while not self.stop.is_set():
                for state in self.reader.take(N=1):
                    if (
                        state is None
                        or int(state.tick) <= 0
                        or int(state.tick) == previous
                    ):
                        continue
                    if len(state.motor_state) < 26:
                        raise ValueError("Need SW1 base, waist and arm feedback")
                    q = vector(
                        [m.q for m in state.motor_state[:26]],
                        26,
                        "read-only body feedback",
                    )
                    self.latest = {
                        "received_monotonic_ns": time.monotonic_ns(),
                        "tick": int(state.tick),
                        "base_position_rad": q[:8].tolist(),
                        "waist_position_rad": q[8:12].tolist(),
                        "arm_position_rad": q[12:26].tolist(),
                    }
                    previous = int(state.tick)
                    self.ready.set()
                self.stop.wait(0.005)
        except BaseException as exc:
            self.error = exc
            self.ready.set()

    def check(self):
        if self.error is not None:
            raise RuntimeError("Read-only body observer failed") from self.error
        sample = self.latest
        if sample is None:
            raise RuntimeError("Read-only body observer is not ready")
        self.guard.check(sample, time.monotonic_ns())
        return sample

    def wait_ready(self):
        if not self.ready.wait(10):
            raise TimeoutError("No read-only body feedback received")
        return self.check()

    def close(self):
        self.stop.set()
        if self.thread is not None:
            self.thread.join(timeout=2)
            if self.thread.is_alive():
                raise TimeoutError("Read-only body observer did not stop")
        self.connection.close()
