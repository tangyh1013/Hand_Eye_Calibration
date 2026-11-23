"""SE(3) helpers: T_A_B maps column coordinates from B into A."""

import numpy as np
from scipy.spatial.transform import Rotation


def transform(rotation, translation):
    result = np.eye(4)
    result[:3, :3] = rotation
    result[:3, 3] = np.asarray(translation).reshape(3)
    return result


def inverse(T):
    return transform(T[:3, :3].T, -T[:3, :3].T @ T[:3, 3])


def pose_vector(T):
    return np.r_[Rotation.from_matrix(T[:3, :3]).as_rotvec(), T[:3, 3]]


def from_vector(vector):
    return transform(Rotation.from_rotvec(vector[:3]).as_matrix(), vector[3:])


def mean_pose(poses):
    poses = np.asarray(poses)
    return transform(
        Rotation.from_matrix(poses[:, :3, :3]).mean().as_matrix(),
        poses[:, :3, 3].mean(axis=0),
    )


def pose_error(estimate, reference):
    delta = inverse(reference) @ estimate
    return {
        "translation_mm": float(np.linalg.norm(delta[:3, 3]) * 1000),
        "rotation_deg": float(
            np.rad2deg(Rotation.from_matrix(delta[:3, :3]).magnitude())
        ),
    }
