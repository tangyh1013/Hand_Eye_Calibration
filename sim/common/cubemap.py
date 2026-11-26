"""Cubemap face axes for the nominal optical coordinate convention."""

import numpy as np

FACE_DIRECTIONS = {
    "front": [0, 0, 1],
    "right": [1, 0, 0],
    "left": [-1, 0, 0],
    "down": [0, 1, 0],
    "up": [0, -1, 0],
    "back": [0, 0, -1],
}


def face_rotation(direction):
    """MuJoCo camera axes expressed in the nominal optical coordinate system."""
    forward = np.asarray(direction, dtype=float)
    up = np.array([0, 0, 1] if abs(forward[1]) > 0.5 else [0, -1, 0])
    right = np.cross(forward, up)
    up = np.cross(right, forward)
    return np.column_stack((right, up, -forward))
