"""Calibration parking orchestration over the SDK's steer/zero-drive interface."""
from pathlib import Path
import xml.etree.ElementTree as ET
import numpy as np

STEER_NAMES = ('left_front_steer_joint', 'right_front_steer_joint',
               'left_rear_steer_joint', 'right_rear_steer_joint')


class WheelParking:
    def __init__(self, config, urdf, trajectory, *, speed_cap=.15):
        joints = {j.attrib['name']: j for j in ET.parse(Path(urdf)).getroot().findall('joint')}
        limits = [joints[name].find('limit').attrib for name in STEER_NAMES]
        mechanical = np.deg2rad(config.steer_mechanical_limit_deg)
        self.lower = np.maximum([float(x['lower']) for x in limits], -mechanical)
        self.upper = np.minimum([float(x['upper']) for x in limits], mechanical)
        self.speed = np.minimum([float(x['velocity']) for x in limits], speed_cap)
        if not np.isfinite([self.lower, self.upper, self.speed]).all() or np.any(self.speed <= 0) or np.any(self.lower >= self.upper):
            raise ValueError('Invalid steering limits')
        angle = np.arctan2(config.track_width / 2 - config.y_offset, config.wheel_base / 2)
        if not 0 < angle < np.pi / 2:
            raise ValueError('Invalid SDK geometry for radial parking')
        self.radial = np.array([angle, -angle, -angle, angle])
        self.trajectory = trajectory
        self.requested = False
        self.phase = 'driving'
        self.target = None
        self.before = None
        self.reset_pending = False

    def targets(self, measured):
        measured = np.asarray(measured, float)
        if measured.shape != (4,) or not np.isfinite(measured).all():
            raise ValueError('Expected four finite measured steering angles')
        if np.any(measured < self.lower) or np.any(measured > self.upper):
            raise ValueError('Measured steering outside parking mechanical limits')
        result = []
        for i, angle in enumerate(self.radial):
            choices = [angle + k*np.pi for k in (-1, 0, 1)
                       if self.lower[i] <= angle + k*np.pi <= self.upper[i]]
            if not choices:
                raise ValueError('No parking angle inside steering limits')
            result.append(min(choices, key=lambda a: abs(a-measured[i])))
        return np.asarray(result)

    def update(self, now, measured):
        """Called on the SDK control thread only. None delegates to normal twist control."""
        if self.phase == 'driving' and self.requested:
            self.before = np.asarray(measured, float).copy()
            self.target = self.targets(measured)
            self.curve = self.trajectory(measured, self.target, self.speed)
            self.start = now
            self.phase = 'parking'
        elif self.phase == 'parked' and not self.requested:
            self.target = self.before.copy()
            self.curve = self.trajectory(measured, self.target, self.speed)
            self.start = now
            self.phase = 'releasing'
        if self.phase in ('parking', 'releasing'):
            q, v, _ = self.curve.at(now-self.start)
            if now-self.start >= self.curve.duration:
                if self.phase == 'parking':
                    self.phase = 'parked'
                else:
                    self.phase = 'driving'
                    self.reset_pending = True
                    return None
            return q, v
        if self.phase == 'parked':
            return self.target.copy(), np.zeros(4)
        return None
