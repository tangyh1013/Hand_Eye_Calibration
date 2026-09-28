"""Pure trajectory and feedback checks. No SDK imports or hardware side effects."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np


def vector(value: object, name: str) -> np.ndarray:
    """Require exactly seven finite arm values in SI units."""
    result = np.asarray(value, dtype=float)
    if result.shape != (7,) or not np.isfinite(result).all():
        raise ValueError(f"{name} must contain exactly seven finite values")
    return result


def positive(value: object, name: str) -> float:
    result = float(value)
    if not np.isfinite(result) or result <= 0:
        raise ValueError(f"{name} must be finite and positive")
    return result


def segment_duration(
    start: np.ndarray, target: np.ndarray, velocity: float, acceleration: float, minimum: float
) -> float:
    """Analytic peak factors for s(u)=10u³−15u⁴+6u⁵; endpoints are at rest."""
    delta = float(np.max(np.abs(target - start)))
    return max(
        positive(minimum, "minimum duration"),
        1.875 * delta / positive(velocity, "velocity"),
        np.sqrt((10 / np.sqrt(3)) * delta / positive(acceleration, "acceleration")),
    )


def interpolate(
    start: np.ndarray, target: np.ndarray, u: float, duration: float
) -> tuple[np.ndarray, np.ndarray]:
    u = float(np.clip(u, 0, 1))
    delta = target - start
    return (
        start + delta * (10 * u**3 - 15 * u**4 + 6 * u**5),
        delta * (30 * u**2 - 60 * u**3 + 30 * u**4) / duration,
    )


@dataclass
class FeedbackGuard:
    stale_s: float
    tracking_rad: float
    torque_limits: np.ndarray
    tick: int | None = None
    changed_at: float | None = None

    def check(
        self, state: dict, now: float, desired: np.ndarray | None
    ) -> tuple[np.ndarray, np.ndarray]:
        q = vector(state["positions"], "observed positions")
        dq = vector(state["velocities"], "observed velocities")
        torque = vector(state["torques"], "observed torques")
        tick = int(state["tick"])
        if tick <= 0 or (self.tick is not None and tick < self.tick):
            raise RuntimeError("Invalid or backwards feedback tick")
        if tick != self.tick:
            self.tick, self.changed_at = tick, now
        if now - self.changed_at > self.stale_s:
            raise RuntimeError("Robot feedback is stale")
        if np.any(np.abs(torque) > self.torque_limits):
            raise RuntimeError("Observed torque exceeds the configured SDK maximum")
        if desired is not None and np.max(np.abs(q - desired)) > self.tracking_rad:
            raise RuntimeError("Robot tracking error exceeds the configured threshold")
        return q, dq
