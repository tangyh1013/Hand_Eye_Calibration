"""Waist-only SDK callback; all image and JSON work runs outside this callback."""

import time

import numpy as np

from real.common.runtime import FeedbackGuard, SettledReplay
from .plan import CAPTURE_TOLERANCE, FIXED_JOINT_TOLERANCE


class WaistReplay:
    def __init__(self, plan, writer, observer, *, cancelled=lambda: False):
        self.plan, self.writer, self.observer = plan, writer, observer
        self.cancelled = cancelled
        self.replay = SettledReplay(plan.segments, position_tolerance=CAPTURE_TOLERANCE)
        self.guard = FeedbackGuard(plan)
        self.elapsed = 0.0
        self.last_command = plan.segments[0].origin.copy()
        self.pending_count = None
        self.pending_since = None
        self.startup_since = None
        self.stable_since = None
        self.started = False
        self.feedback_checks = 0

    def __call__(self, loop, waist):
        if self.cancelled():
            loop.stop()
            return
        state = waist.get_state()
        now_ns = time.monotonic_ns()
        now = now_ns / 1e9
        states = {"waist": state}
        self.guard.check(states, now, self.last_command)
        if abs(state.position[0] - self.plan.fixed_first_joint) > FIXED_JOINT_TOLERANCE:
            raise RuntimeError(
                "waist_joint1 moved more than 0.005 rad; bottom camera mount is no longer fixed"
            )
        fixed_body = self.observer.check()
        if self.writer.error is not None:
            raise RuntimeError(
                "Capture writer failed; stopping waist"
            ) from self.writer.error
        if self.writer.observe_feedback is not None:
            self.writer.observe_feedback(states)
        self.feedback_checks += 1
        if not np.isfinite(loop.dt) or not 0 <= loop.dt <= 0.1:
            raise RuntimeError("Waist control interval is invalid or exceeded 100 ms")

        # Keep a measured hold until all drives have been stationary for 0.5 s.
        if not self.started:
            if self.startup_since is None:
                self.startup_since = now
            if self.guard.start_ready(states):
                if self.stable_since is None:
                    self.stable_since = now
                self.started = now - self.stable_since >= 0.5
            else:
                self.stable_since = None
            if now - self.startup_since > 5:
                raise TimeoutError("Waist did not become stationary during startup")
            q, dq, ddq = self.last_command, np.zeros(4), np.zeros(4)
        elif self.pending_count is not None:
            # Do not start the next move until all four PNGs and matched FK are saved.
            if now - self.pending_since > 10:
                raise TimeoutError("Capture did not finish within 10 s")
            if self.writer.count >= self.pending_count:
                self.pending_count = None
            q, dq, ddq = self.last_command, np.zeros(4), np.zeros(4)
        else:
            self.elapsed += loop.dt
            q, dq, ddq, event = self.replay.step(
                self.elapsed, state.position, state.velocity
            )
            if event is not None:
                record = {
                    **event,
                    "synthetic_feedback": False,
                    "gripper_frame": "body_face",
                    "event_monotonic_ns": now_ns,
                    "desired_waist_q_rad": q.tolist(),
                    "stable_window_monotonic_ns_estimate": [
                        now_ns - round(event["stable_duration_s"] * 1e9),
                        now_ns,
                    ],
                    "fixed_body_check": fixed_body,
                    "observed": {
                        "waist": {
                            **{
                                key: getattr(state, key).tolist()
                                for key in (
                                    "position",
                                    "velocity",
                                    "torque",
                                    "motor_status",
                                    "temperature",
                                )
                            },
                            **{
                                key: int(getattr(state, key))
                                for key in (
                                    "tick",
                                    "sample_tick",
                                    "published_monotonic_ns",
                                )
                            },
                        }
                    },
                }
                self.pending_count = self.writer.count + 1
                self.pending_since = now
                self.writer.submit(record)
        if (
            not all(np.isfinite(v).all() for v in (q, dq, ddq))
            or np.any(q < self.plan.lower)
            or np.any(q > self.plan.upper)
        ):
            raise RuntimeError("Invalid waist command")
        if q[0] != self.plan.fixed_first_joint or dq[0] != 0 or ddq[0] != 0:
            raise RuntimeError("Refusing to command movement of waist_joint1")
        if np.max(np.abs(dq)) > 0.15 + 1e-9 or np.max(np.abs(ddq)) > 0.30 + 1e-9:
            raise RuntimeError("Waist velocity/acceleration exceeds planned limits")
        # Omit torques: preserve AdvancedWaistController gravity and torque protection.
        waist.set_positions(q, velocities=dq, accelerations=ddq)
        self.last_command = q.copy()
        if self.replay.done and self.pending_count is None:
            loop.stop()


def execute(plan, output, network_interface, writer, observer, *, cancelled=lambda: False):
    """Called only after --execute; Robot owns the waist channel and its teardown."""
    import stark_telemetry as tlm
    from stark_sdk_py.robot import Robot

    robot = None
    tlm.configure(False)
    try:
        if cancelled():
            raise InterruptedError("Waist replay cancelled before opening control")
        observer.check()
        robot = Robot.load_from_config(
            file_path=str(output / "robot_config.json"),
            network_interface=network_interface,
            load_visualizers=False,
        )
        if set(robot.controllers) != {"waist"}:
            raise RuntimeError("Only the waist controller may be registered")
        waist = robot.get_waist_controller("waist")
        if waist is None or tuple(waist.joint_chain.names) != plan.joint_names:
            raise RuntimeError("SDK waist controller joint order mismatch")
        # The SDK seeds its command with measured positions before releasing Hold.
        waist.reset_commanded_positions(from_robot=True)
        waist.set_base_acceleration(None)
        observed = waist.get_state().position
        if np.max(np.abs(observed - plan.segments[0].origin)) > 0.005:
            raise RuntimeError("Waist changed since read-only startup preflight")
        driver = WaistReplay(plan, writer, observer, cancelled=cancelled)
        robot.add_control_loop(driver, waist)
        robot.run_control_loops()
        if cancelled():
            raise InterruptedError("Waist replay cancelled")
        if not driver.replay.done:
            raise RuntimeError("Waist replay stopped before the return to pose2")
        return {
            "completed": True,
            "trajectory_elapsed_s": driver.elapsed,
            "feedback_checks": driver.feedback_checks,
            "sdk_runtime": robot.get_runtime_status(),
        }
    finally:
        try:
            if robot is not None:
                robot.close()
        finally:
            tlm.shutdown()
