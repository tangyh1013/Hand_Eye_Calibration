"""Calibration-only motion phases; file/image work remains in CaptureWriter."""

import time
from types import SimpleNamespace
import numpy as np

from real.common.motion import WAIST_NAMES, Segment
from real.common.runtime import FeedbackGuard, SettledReplay
from .front_plan import HOME, anchor_stations, joint_duration, wrap
from .front_base import Parking, WheelOdometry, station_twist


class Driver:
    def __init__(self, plan, settings, steer_limits, writer, observer, speed):
        self.plan, self.writer, self.observer, self.speed = (
            plan,
            writer,
            observer,
            speed,
        )
        guard_plan = SimpleNamespace(
            groups={"waist": WAIST_NAMES},
            joint_names=WAIST_NAMES,
            lower=plan.limits[:, 0],
            upper=plan.limits[:, 1],
            torque_limits={"waist": np.array(settings["waist"]["torque_max_limit"])},
        )
        self.guard = FeedbackGuard(guard_plan)
        self.parking = Parking(settings["mobile_base"], steer_limits)
        self.odom = WheelOdometry()
        self.targets = anchor_stations(plan.rows, np.zeros(3))
        self.q = HOME.copy()
        self.phase = "startup"
        self.phase_start = None
        self.index = 0
        self.stable = None
        self.done = False
        self.checks = 0
        self.last_base_tick = None
        self.last_base_progress = None
        self.station_pose = None
        self.last_q_sample = None

    def enter(self, phase, now):
        self.phase = phase
        self.phase_start = now
        self.stable = None

    def steady(self, condition, now, duration):
        if not condition:
            self.stable = None
        elif self.stable is None:
            self.stable = now
        return self.stable is not None and now - self.stable >= duration

    def begin_waist(self, now, target, capture):
        segment = Segment(
            self.q.copy(),
            np.array(target),
            joint_duration(self.q, target, self.speed),
            2.0,
            "waist",
            capture,
            WAIST_NAMES,
        )
        self.replay = SettledReplay([segment], position_tolerance=0.01)
        self.enter("waist", now)

    def check_base(self, state, now):
        for field in ("position", "velocity", "torque"):
            x = np.asarray(getattr(state, field))
            if x.shape != (8,) or not np.isfinite(x).all():
                raise ValueError("Invalid base " + field)
        if not 0 <= now - state.published_monotonic_ns / 1e9 <= 0.5:
            raise RuntimeError("Stale base feedback")
        if state.tick != self.last_base_tick:
            self.last_base_tick = state.tick
            self.last_base_progress = now
        if self.last_base_progress is None or now - self.last_base_progress > 0.5:
            raise RuntimeError("Base feedback counter stopped")
        status = np.asarray(state.motor_status)
        temp = np.asarray(state.temperature)
        if (
            status.shape != (8,)
            or status.dtype.kind not in "ui"
            or np.any((status & 0x6F) != 0x27)
        ):
            raise RuntimeError("Base drives not operation enabled")
        if temp.shape != (8, 2) or not np.isfinite(temp).all() or temp.max() >= 75:
            raise RuntimeError("Base temperature invalid/excessive")
        if np.any(state.position[:4] < self.parking.limits[:, 0]) or np.any(
            state.position[:4] > self.parking.limits[:, 1]
        ):
            raise RuntimeError("Base steering outside mechanical limits")

    def __call__(self, loop, base, waist):
        now_ns = time.monotonic_ns()
        now = now_ns / 1e9
        if not np.isfinite(loop.dt) or not 0 < loop.dt <= 0.1:
            raise RuntimeError("Control period outside (0,100 ms]")
        if self.phase_start is None:
            self.phase_start = now
        ws, bs = waist.get_state(), base.get_state()
        states = {"waist": ws}
        self.observer.check()
        self.guard.check(states, now, self.q)
        self.check_base(bs, now)
        self.writer.observe_feedback(states)
        if self.writer.error is not None:
            raise RuntimeError("Capture failed") from self.writer.error
        measured_twist = base.post_processor.estimate_twist(
            bs.velocity[4:], bs.position[:4]
        )
        pose = self.odom.update(int(bs.published_monotonic_ns), measured_twist)
        self.checks += 1
        zero = np.zeros(4)
        dq = zero
        ddq = zero
        base_stopped = (
            np.max(np.abs(bs.velocity[4:])) < 0.03
            and np.linalg.norm(measured_twist[:2]) < 0.003
            and abs(measured_twist[2]) < 0.003
        )
        if self.phase in ("waist", "saving"):
            if not base_stopped:
                raise RuntimeError("Wheel motion during stationary capture")
            delta = pose - self.station_pose
            delta[2] = wrap(delta[2])
            if np.linalg.norm(delta[:2]) > 0.002 or abs(delta[2]) > 0.002:
                raise RuntimeError("Base drift inside a calibration station")
            if np.max(np.abs(bs.position[:4] - self.parking.target)) > 0.02:
                raise RuntimeError("X parking did not hold")
        if self.phase == "startup":
            base.hard_stop()
            if self.steady(
                base_stopped and np.max(np.abs(ws.velocity)) < 0.03, now, 0.5
            ):
                self.parking.begin(now, bs.position[:4])
                self.enter("park", now)
            elif now - self.phase_start > 5:
                raise TimeoutError("Startup did not settle")
        elif self.phase in ("park", "release"):
            if not base_stopped:
                raise RuntimeError("Wheels moved during steering parking")
            steer, velocity = self.parking.sample(now)
            if np.max(np.abs(bs.position[:4] - steer)) > 0.15:
                raise RuntimeError("Steering tracking error")
            base.set_steer_and_wheel(steer, zero, steer_vel=velocity)
            settled = (
                now - self.parking.start >= self.parking.duration
                and np.max(np.abs(bs.position[:4] - self.parking.target)) < 0.01
            )
            if self.steady(settled, now, 0.5):
                if self.phase == "release":
                    base.reset_post_process(from_robot=True)
                    self.enter("drive", now)
                else:
                    self.station_pose = pose.copy()
                    row = self.plan.rows[self.index]
                    self.begin_waist(
                        now,
                        row["q_rad"],
                        {
                            **row,
                            "use": "fit" if row["split"] == "train" else "validation",
                        },
                    )
            elif now - self.phase_start > self.parking.duration + 5:
                raise TimeoutError("Parking steering did not settle")
        elif self.phase == "drive":
            target = self.targets[self.plan.rows[self.index]["station_id"]]
            delta = target - pose
            delta[2] = wrap(delta[2])
            close = np.linalg.norm(delta[:2]) < 0.008 and abs(delta[2]) < 0.005
            command = np.zeros(3) if close else station_twist(pose, target, self.speed)
            base.set_twist(*command, dt=loop.dt, smooth=True)
            if self.steady(close and base_stopped, now, 1.0):
                base.hard_stop()
                self.parking.begin(now, bs.position[:4])
                self.enter("park", now)
            elif now - self.phase_start > 180 / self.speed:
                raise TimeoutError("Base station not reached")
        elif self.phase == "waist":
            base.set_steer_and_wheel(self.parking.target, zero)
            self.q, dq, ddq, event = self.replay.step(
                now - self.phase_start, ws.position, ws.velocity
            )
            if event is not None:
                record = {
                    **event,
                    "synthetic_feedback": False,
                    "gripper_frame": "body_face",
                    "event_monotonic_ns": now_ns,
                    "stable_window_monotonic_ns_estimate": [
                        now_ns - round(event["stable_duration_s"] * 1e9),
                        now_ns,
                    ],
                    "desired_waist_q_rad": self.q.tolist(),
                    "wheel_odometry_xyyaw_estimate": pose.tolist(),
                    "observed": {
                        "waist": {
                            k: getattr(ws, k).tolist()
                            for k in ("position", "velocity", "torque")
                        },
                        "base": {
                            k: getattr(bs, k).tolist()
                            for k in ("position", "velocity", "torque")
                        },
                    },
                }
                self.pending = self.writer.count + 1
                self.writer.submit(record)
                self.enter("saving", now)
            elif self.replay.done:
                self.done = True
                loop.stop()
        elif self.phase == "saving":
            base.set_steer_and_wheel(self.parking.target, zero)
            if self.writer.count >= self.pending:
                previous = self.plan.rows[self.index]["station_id"]
                self.index += 1
                if self.index == len(self.plan.rows):
                    self.begin_waist(now, HOME, None)
                elif self.plan.rows[self.index]["station_id"] != previous:
                    self.parking.begin(now, bs.position[:4], release=True)
                    self.enter("release", now)
                else:
                    row = self.plan.rows[self.index]
                    self.begin_waist(
                        now,
                        row["q_rad"],
                        {
                            **row,
                            "use": "fit" if row["split"] == "train" else "validation",
                        },
                    )
            elif now - self.phase_start > 30:
                raise TimeoutError("Four-image save did not complete")
        if np.any(self.q < self.plan.limits[:, 0]) or np.any(
            self.q > self.plan.limits[:, 1]
        ):
            raise RuntimeError("Waist command outside URDF limits")
        if np.max(np.abs(dq)) > 0.15 + 1e-9 or np.max(np.abs(ddq)) > 0.3 + 1e-9:
            raise RuntimeError("Waist command exceeds motion bounds")
        waist.set_positions(self.q, velocities=dq, accelerations=ddq)
