"""Execute SDK stopped-wheel reorientation using its existing quintic builder."""
import numpy as np


class SteerTransition:
    def __init__(self, trajectory, velocity_limit):
        self.trajectory = trajectory
        self.velocity_limit = np.asarray(velocity_limit, float)
        self.curve = None
        self.phase = 'sdk'

    def clear(self):
        self.curve = None
        self.phase = 'sdk'

    def command(self, now, measured, processor, next_frame):
        if self.curve is None:
            frame = next_frame()
            if frame.steer_transition_state != 'reorienting' or np.max(np.abs(frame.wheel_velocities)) > 1e-9:
                self.phase = 'sdk'
                return frame.steer_positions, frame.wheel_velocities, np.zeros(4)
            self.curve = self.trajectory(measured, frame.steer_positions, self.velocity_limit,
                                         40., speed_cap=8., minimum_duration=.05)
            self.start = now
            self.phase = 'quintic_reorientation'
        q, v, _ = self.curve.at(now - self.start)
        if now - self.start >= self.curve.duration:
            self.clear()
        return q, np.zeros(4), v
