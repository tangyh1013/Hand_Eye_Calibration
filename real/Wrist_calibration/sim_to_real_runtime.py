"""Feedback gates and settled-stop playback, independent of DDS and Robot."""

import numpy as np

from sim_to_real_plan import ARM_GROUP_NAMES, GROUP_NAMES, vector

START_TOLERANCE = 0.03
TRACKING_TOLERANCE = 0.10
SETTLED_POSITION_TOLERANCE = 0.02
SETTLED_VELOCITY = 0.03
STALE_S = 0.5
SETTLE_TIMEOUT_S = 5.0
MAX_TEMPERATURE_C = 75.0


def arm_feedback(states):
    return np.r_[states["left_arm"].position, states["right_arm"].position]


def velocities(states):
    return np.concatenate([states[group].velocity for group in GROUP_NAMES])


class FeedbackGuard:
    def __init__(self, plan):
        self.plan = plan
        self.last_ticks = {}
        self.last_progress = {}

    def check_start(self, states):
        observed_q = vector(arm_feedback(states), 14, "startup arm positions")
        observed_waist = vector(states["waist"].position, 4, "startup waist")
        observed_velocity = vector(velocities(states), 18, "startup velocities")
        if np.max(np.abs(observed_q)) > START_TOLERANCE:
            raise RuntimeError(
                "Arms must already be within 0.03 rad of the zero-angle pose2 entry"
            )
        if np.max(np.abs(observed_waist - self.plan.waist)) > START_TOLERANCE:
            raise RuntimeError(
                "Waist is not at the planned pose2; it will not be repositioned"
            )
        if np.max(np.abs(observed_velocity)) > SETTLED_VELOCITY:
            raise RuntimeError("Robot must be stationary before starting calibration")

    def check(self, states, now, desired_q, waist_reference):
        for group, names in GROUP_NAMES.items():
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
            if group not in ARM_GROUP_NAMES:
                # A mechanically locked waist need not be OPERATION ENABLED.
                # It has no command/torque controller in this application.
                continue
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
        observed_q = arm_feedback(states)
        if np.any(observed_q < self.plan.lower) or np.any(observed_q > self.plan.upper):
            raise RuntimeError("Observed arm position exceeds model limits")
        if np.max(np.abs(observed_q - desired_q)) > TRACKING_TOLERANCE:
            raise RuntimeError("Arm tracking error exceeds 0.10 rad")
        if np.max(np.abs(states["waist"].position - waist_reference)) > START_TOLERANCE:
            raise RuntimeError("Waist drift exceeds 0.03 rad")


class SettledReplay:
    """One monotonic clock. Each segment waits for a continuous stable dwell."""

    def __init__(self, segments):
        self.segments = tuple(segments)
        if not self.segments:
            raise ValueError("Replay requires at least one segment")
        self.index = 0
        self.started = 0.0
        self.stable_since = None
        self.last_elapsed = 0.0
        self.done = False

    def step(self, elapsed, observed_q, observed_velocity):
        if not np.isfinite(elapsed) or elapsed < self.last_elapsed or self.done:
            raise ValueError("Invalid replay time or playback is already complete")
        self.last_elapsed = elapsed
        segment = self.segments[self.index]
        local = elapsed - self.started
        q, dq, ddq = segment.sample(local)
        event = None
        if local >= segment.move_s:
            if local - segment.move_s > segment.hold_s + SETTLE_TIMEOUT_S:
                raise TimeoutError(
                    f"Segment {self.index}: feedback did not settle before timeout"
                )
            observed_q = vector(observed_q, 14, "observed arm positions")
            observed_velocity = vector(
                observed_velocity, 18, "observed arm/waist velocity"
            )
            stable = (
                np.max(np.abs(observed_q - segment.target))
                <= SETTLED_POSITION_TOLERANCE
                and np.max(np.abs(observed_velocity)) <= SETTLED_VELOCITY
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
                    }
                self.index += 1
                self.started = elapsed
                self.stable_since = None
                self.done = self.index == len(self.segments)
        return q, dq, ddq, event
