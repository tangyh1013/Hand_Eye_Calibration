"""Feedback gates and settled-stop playback, independent of DDS and Robot."""

import numpy as np

from .motion import (
    ARM_GROUP_NAMES,
    HOME_POSITION_TOLERANCE,
    SETTLED_POSITION_TOLERANCE,
    vector,
)

TRACKING_TOLERANCE = 0.10
SETTLED_VELOCITY = 0.03
STALE_S = 0.5
SETTLE_TIMEOUT_S = 5.0
MAX_TEMPERATURE_C = 75.0


def arm_feedback(states, groups=ARM_GROUP_NAMES):
    return np.concatenate([states[group].position for group in groups])


def velocities(states, groups=ARM_GROUP_NAMES):
    return np.concatenate([states[group].velocity for group in groups])


class FeedbackGuard:
    def __init__(self, plan):
        self.plan = plan
        self.groups = plan.groups
        self.names = plan.joint_names
        self.label = "Waist" if tuple(self.groups) == ("waist",) else "Arm"
        self.last_ticks = {}
        self.last_progress = {}

    def start_ready(self, states):
        """Wait for a stationary measured hold before the preflighted return."""
        return np.max(np.abs(velocities(states, self.groups))) <= SETTLED_VELOCITY

    def check(self, states, now, desired_q, *, fixed_groups=()):
        desired_q = vector(desired_q, len(self.names), "desired arm positions")
        offset = 0
        for group, names in self.groups.items():
            state = states[group]
            for field in ("position", "velocity", "torque"):
                values = np.asarray(getattr(state, field))
                if values.shape != (len(names),) or not np.isfinite(values).all():
                    raise ValueError(f"Invalid {group} feedback: {field}")
            tick = int(state.tick)
            age = now - int(state.published_monotonic_ns) / 1e9
            if tick <= 0 or not 0 <= age <= STALE_S:
                raise RuntimeError(
                    f"{group}: stale/unavailable feedback, age={age:.3f}s"
                )
            if self.last_ticks.get(group) != tick:
                self.last_ticks[group], self.last_progress[group] = tick, now
            if now - self.last_progress[group] > STALE_S:
                raise RuntimeError(f"{group}: feedback counter stopped advancing")
            status = np.asarray(state.motor_status)
            if (
                status.shape != (len(names),)
                or status.dtype.kind not in "ui"
                or np.any((status & 0x006F) != 0x0027)
                or np.any(status & 0x0008)
            ):
                raise RuntimeError(f"{group}: drive is not OPERATION ENABLED")
            temperature = np.asarray(state.temperature)
            if (
                temperature.shape != (len(names), 2)
                or not np.isfinite(temperature).all()
                or np.max(temperature) >= MAX_TEMPERATURE_C
            ):
                raise RuntimeError(f"{group}: invalid/over-temperature feedback")
            if np.any(np.abs(state.torque) > self.plan.torque_limits[group]):
                raise RuntimeError(
                    f"{group}: observed torque exceeds its configured peak limit"
                )
            if group in fixed_groups:
                error = np.abs(state.position - desired_q[offset : offset + len(names)])
                if np.max(error) > HOME_POSITION_TOLERANCE:
                    index = int(np.argmax(error))
                    raise RuntimeError(
                        f"{group}: pose2 hold drift at {names[index]}, "
                        f"error_rad={error[index]:.6f} (limit={HOME_POSITION_TOLERANCE:.6f})"
                    )
            offset += len(names)
        observed_q = arm_feedback(states, self.groups)
        if np.any(observed_q < self.plan.lower) or np.any(observed_q > self.plan.upper):
            raise RuntimeError(f"Observed {self.label.lower()} position exceeds model limits")
        error = observed_q - desired_q
        if np.max(np.abs(error)) > TRACKING_TOLERANCE:
            index = int(np.argmax(np.abs(error)))
            raise RuntimeError(
                f"{self.label} tracking error exceeds 0.10 rad: {self.names[index]}, "
                f"desired_q_rad={desired_q[index]:.6f}, "
                f"observed_q_rad={observed_q[index]:.6f}, error_rad={error[index]:.6f}"
            )


class SettledReplay:
    """One monotonic clock. Each segment waits for a continuous stable dwell."""

    def __init__(self, segments, *, position_tolerance=SETTLED_POSITION_TOLERANCE):
        self.segments = tuple(segments)
        if not self.segments:
            raise ValueError("Replay requires at least one segment")
        self.names = self.segments[0].joint_names
        if any(s.joint_names != self.names for s in self.segments):
            raise ValueError("All replay segments must control the same joints")
        if (
            not np.isfinite(position_tolerance)
            or not 0 < position_tolerance <= SETTLED_POSITION_TOLERANCE
        ):
            raise ValueError("Invalid capture position tolerance")
        self.position_tolerance = float(position_tolerance)
        self.index = 0
        self.started = 0.0
        self.stable_since = None
        self.last_elapsed = 0.0
        self.last_observed_q = None
        self.done = False

    def step(self, elapsed, observed_q, observed_velocity):
        if not np.isfinite(elapsed) or elapsed < self.last_elapsed or self.done:
            raise ValueError("Invalid replay time or playback is already complete")
        observed_q = vector(observed_q, len(self.names), "observed arm positions")
        observed_velocity = vector(
            observed_velocity, len(self.names), "observed arm velocity"
        )
        interval = elapsed - self.last_elapsed
        position_velocity = None
        if self.last_observed_q is not None and interval > 0:
            position_velocity = (observed_q - self.last_observed_q) / interval
        self.last_observed_q = observed_q
        self.last_elapsed = elapsed
        segment = self.segments[self.index]
        local = elapsed - self.started
        q, dq, ddq = segment.sample(local)
        event = None
        if local >= segment.move_s:
            error = np.abs(observed_q - segment.target)
            position_tolerance = (
                HOME_POSITION_TOLERANCE
                if segment.side == "alignment"
                else self.position_tolerance
            )
            if local - segment.move_s > segment.hold_s + SETTLE_TIMEOUT_S:
                index = int(np.argmax(error))
                position_speed = (
                    f"{np.max(np.abs(position_velocity)):.6f}"
                    if position_velocity is not None
                    else "unavailable"
                )
                raise TimeoutError(
                    f"Segment {self.index} ({segment.side}, capture={segment.capture['id'] if segment.capture else 'none'}): feedback did not settle before timeout; "
                    f"max position error={error[index]:.6f} rad at {self.names[index]} "
                    f"(limit={position_tolerance:.6f}), "
                    f"desired_q_rad={segment.target[index]:.6f}, observed_q_rad={observed_q[index]:.6f}, "
                    f"position-derived max speed={position_speed} rad/s "
                    f"(limit={SETTLED_VELOCITY:.6f}), "
                    f"raw max speed={np.max(np.abs(observed_velocity)):.6f} rad/s"
                )
            stable = (
                position_velocity is not None
                and np.max(error) <= position_tolerance
                and np.max(np.abs(position_velocity)) <= SETTLED_VELOCITY
            )
            if not stable:
                self.stable_since = None
            elif self.stable_since is None:
                self.stable_since = elapsed
            if (
                self.stable_since is not None
                and elapsed - self.stable_since >= segment.hold_s
            ):
                if segment.capture is not None:
                    event = {
                        **segment.capture,
                        "side": segment.side,
                        "elapsed_s": elapsed,
                        "stable_start_elapsed_s": self.stable_since,
                        "stable_duration_s": elapsed - self.stable_since,
                        "settled_position_velocity_rad_s": position_velocity.tolist(),
                    }
                elif segment.side == "alignment":
                    event = {
                        "event": "initial_position_ready",
                        "elapsed_s": elapsed,
                        "settled_position_velocity_rad_s": position_velocity.tolist(),
                    }
                self.index += 1
                self.started = elapsed
                self.stable_since = None
                self.done = self.index == len(self.segments)
        return q, dq, ddq, event
