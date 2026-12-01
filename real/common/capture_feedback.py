"""Named-chain feedback snapshots for exposure pairing, without command writers."""

from collections import deque
import threading
import time

import numpy as np

from real.common.motion import ARM_GROUP_NAMES, ARM_NAMES

MAX_FEEDBACK_GAP_NS = 50_000_000


def relative_gripper_transform(kinematics, q, gripper_frame):
    """T_body_face_gripper; upstream waist transforms cancel algebraically."""
    positions = dict(zip(ARM_NAMES, q, strict=True))
    return np.linalg.solve(kinematics.transform("body_face", positions),
                           kinematics.transform(gripper_frame, positions))


class RobotHistory:
    """Bounded snapshots; the 200 Hz observer never waits for the consumer lock."""

    def __init__(self, groups=None):
        self.groups = dict(ARM_GROUP_NAMES if groups is None else groups)
        if not self.groups or any(not names for names in self.groups.values()):
            raise ValueError("Feedback history needs named joint groups")
        self.names = tuple(name for names in self.groups.values() for name in names)
        if len(set(self.names)) != len(self.names):
            raise ValueError("Feedback joint names must be unique")
        self.samples = deque(maxlen=1200)
        self.lock = threading.Lock()
        self.skipped = 0

    def observe(self, states):
        if not self.lock.acquire(blocking=False):
            self.skipped += 1
            return
        try:
            self.samples.append(
                {
                    "observed_monotonic_ns": time.monotonic_ns(),
                    "groups": {
                        group: {
                            **{
                                field: getattr(states[group], field).tolist()
                                for field in ("position", "velocity", "torque")
                            },
                            "published_monotonic_ns": int(
                                states[group].published_monotonic_ns
                            ),
                            "tick": int(states[group].tick),
                            "sample_tick": int(states[group].sample_tick),
                        }
                        for group in self.groups
                    },
                }
            )
        finally:
            self.lock.release()

    def match(self, timestamp_ns):
        with self.lock:
            samples = list(self.samples)
        positions, velocities, torques, evidence = [], [], [], {}
        for group, names in self.groups.items():
            # Published host timestamps label feedback availability, not encoder exposure.
            unique = {
                s["groups"][group]["published_monotonic_ns"]: s["groups"][group]
                for s in samples
            }
            before = [t for t in unique if t <= timestamp_ns]
            after = [t for t in unique if t >= timestamp_ns]
            if not before or not after:
                raise RuntimeError(
                    f"{group}: image pairing time is outside robot feedback history"
                )
            t0, t1 = max(before), min(after)
            if t0 <= 0 or t1 - t0 > MAX_FEEDBACK_GAP_NS:
                raise RuntimeError(f"{group}: feedback bracket exceeds 50 ms")
            alpha = (timestamp_ns - t0) / (t1 - t0) if t1 > t0 else 0.0
            a, b = unique[t0], unique[t1]
            for field, result in (
                ("position", positions),
                ("velocity", velocities),
                ("torque", torques),
            ):
                values = (1 - alpha) * np.asarray(a[field]) + alpha * np.asarray(
                    b[field]
                )
                if values.shape != (len(names),) or not np.isfinite(values).all():
                    raise ValueError(f"{group}: invalid feedback {field}")
                result.extend(values.tolist())
            evidence[group] = {
                "before": a,
                "after": b,
                "interpolation_fraction": alpha,
                "bracket_gap_ns": t1 - t0,
            }
        return {
            "joint_names": self.names,
            "observed_q_rad": positions,
            "observed_velocity_rad_s": velocities,
            "observed_torque_nm": torques,
            "feedback_pairing": evidence,
            "feedback_timestamp_semantics": "SDK host publication time, not encoder acquisition time",
            "history_samples_skipped": self.skipped,
        }

    def window(self, start_ns, end_ns):
        """Retain measured evidence around a stop for later clock alignment."""
        with self.lock:
            return [s for s in self.samples if start_ns - 1_000_000_000 <= s["observed_monotonic_ns"] <= end_ns]
