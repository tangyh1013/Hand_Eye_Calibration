"""Small calibration station controller using measured wheels and SDK set_twist.

Wheel integration is a relative positioning estimate, never extrinsic ground
truth. The offline solver estimates a separate board pose for each station.
No navigation/localization runtime is required.
"""

import numpy as np
from .front_plan import quintic, joint_duration, wrap


class WheelOdometry:
    def __init__(self):
        self.pose = np.zeros(3)
        self.last_ns = None

    def update(self, timestamp_ns, twist):
        twist = np.asarray(twist, float)
        if twist.shape != (3,) or not np.isfinite(twist).all():
            raise ValueError("Invalid measured base twist")
        if np.linalg.norm(twist[:2]) > 0.18 or abs(twist[2]) > 0.18:
            raise RuntimeError("Measured base speed exceeds calibration envelope")
        if self.last_ns is not None:
            dt = (timestamp_ns - self.last_ns) / 1e9
            if dt < 0 or dt > 0.1:
                raise RuntimeError("Base feedback time discontinuity")
            a = self.pose[2] + twist[2] * dt / 2
            c, s = np.cos(a), np.sin(a)
            self.pose[:2] += np.array([[c, -s], [s, c]]) @ twist[:2] * dt
            self.pose[2] = wrap(self.pose[2] + twist[2] * dt)
        self.last_ns = timestamp_ns
        return self.pose.copy()


def station_twist(pose, target, speed):
    delta = np.asarray(target) - pose
    delta[2] = wrap(delta[2])
    a = pose[2]
    c, s = np.cos(a), np.sin(a)
    velocity = np.array([[c, s], [-s, c]]) @ delta[:2] * 0.8
    velocity *= min(1.0, 0.08 * speed / max(np.linalg.norm(velocity), 1e-12))
    return np.r_[velocity, np.clip(0.8 * delta[2], -0.08 * speed, 0.08 * speed)]


class Parking:
    """Reference radial X parking, nearest equivalent angle inside SDK limits."""

    def __init__(self, config, limits):
        from stark_sdk_py.control.mobile_base_control.mobile_base_post_processor import (
            MobileBasePostProcessConfig,
        )

        geometry = MobileBasePostProcessConfig.from_controller_config(config)
        self.limits = np.asarray(limits)
        self.angle = np.arctan2(
            geometry.track_width / 2 - geometry.y_offset, geometry.wheel_base / 2
        )
        self.radial = np.array([1, -1, -1, 1]) * self.angle
        self.before = None
        self.target = None
        self.start = None
        self.duration = None
        self.origin = None

    def begin(self, now, measured, release=False):
        measured = np.asarray(measured, float)
        if measured.shape != (4,) or not np.isfinite(measured).all():
            raise ValueError("Invalid steering feedback")
        if np.any(measured < self.limits[:, 0]) or np.any(measured > self.limits[:, 1]):
            raise RuntimeError("Steering outside limits")
        if release:
            if self.before is None:
                raise RuntimeError("Parking release without prior park")
            target = self.before.copy()
        else:
            self.before = measured.copy()
            target = []
            for i, a in enumerate(self.radial):
                choices = [
                    a + k * np.pi
                    for k in (-1, 0, 1)
                    if self.limits[i, 0] <= a + k * np.pi <= self.limits[i, 1]
                ]
                if not choices:
                    raise ValueError("No legal X parking angle")
                target.append(min(choices, key=lambda x: abs(x - measured[i])))
        self.origin = measured.copy()
        self.target = np.array(target)
        self.start = now
        self.duration = joint_duration(self.origin, self.target)

    def sample(self, now):
        return quintic(self.origin, self.target, self.duration, now - self.start)[:2]


class ArmPose2Guard:
    def check(self, sample, now_ns):
        if not 0 <= now_ns - sample["received_monotonic_ns"] <= 500_000_000:
            raise RuntimeError("Arm feedback is stale")
        q = np.asarray(sample["arm_position_rad"])
        if q.shape != (14,) or not np.isfinite(q).all() or np.max(np.abs(q)) > 0.03:
            raise RuntimeError(
                "Both arms must remain in pose2; this run controls only base and waist"
            )
