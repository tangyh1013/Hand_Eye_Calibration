"""Pure geometric calculations shared by collection verification and offline fitting."""

import numpy as np
from scipy.spatial.transform import Rotation

JOINTS = ["waist_joint1", "waist_joint2", "waist_joint3", "body_face_joint"]


def make_transform(rotation, translation):
    T = np.eye(4)
    T[:3, :3] = rotation
    T[:3, 3] = translation
    return T


def corrected(T, delta):
    out = np.array(T, copy=True)
    out[:3, :3] = Rotation.from_rotvec(delta[3:6]).as_matrix() @ out[:3, :3]
    out[:3, 3] += delta[:3]
    return out


def fk(q, chain):
    q = np.atleast_2d(q)
    out = np.broadcast_to(np.eye(4), (len(q), 4, 4)).copy()
    for i, j in enumerate(chain):
        fixed = np.asarray(j["parent_from_body_zero"])
        rotation = Rotation.from_rotvec(
            (q[:, i] - j["reference_qpos"])[:, None] * np.array(j["axis"])
        ).as_matrix()
        center = np.array(j["center"])
        moving = np.broadcast_to(np.eye(4), (len(q), 4, 4)).copy()
        moving[:, :3, :3] = rotation
        moving[:, :3, 3] = center - np.einsum("nij,j->ni", rotation, center)
        out = out @ fixed @ moving
    return out


def tag_points(identity, board):
    n = board["rows"]
    side = board["tag_side_m"]
    spacing = board["spacing_m"]
    center = np.array(
        [
            (identity % n - (n - 1) / 2) * spacing,
            (identity // n - (n - 1) / 2) * spacing,
            0.0,
        ]
    )
    return (
        center + np.array([[-1, 1, 0], [1, 1, 0], [1, -1, 0], [-1, -1, 0]]) * side / 2
    )


def pose_error(a, b):
    a = np.asarray(a)
    b = np.asarray(b)
    return {
        "translation_mm": float(np.linalg.norm(a[:3, 3] - b[:3, 3]) * 1000),
        "rotation_deg": float(
            np.rad2deg(Rotation.from_matrix(a[:3, :3] @ b[:3, :3].T).magnitude())
        ),
    }


def parent_poses(q, nominal):
    q = np.atleast_2d(q)
    names = camera_order(nominal)
    depths = nominal["camera_chain_depths"]
    return np.stack([fk(q, nominal["chain"][: depths[name]]) for name in names], axis=1)


def camera_order(nominal):
    """Explicit optimizer ordering; legacy JSON object insertion order is not a contract."""
    order = nominal.get("camera_order")
    if order is None:
        order = sorted(
            nominal["camera_parents"],
            key=lambda n: (nominal["camera_chain_depths"][n], n),
        )
    if len(order) != 4 or set(order) != set(nominal["camera_parents"]):
        raise ValueError("Invalid four-camera order")
    depths = [nominal["camera_chain_depths"][n] for n in order]
    if depths != [0, 0, 4, 4]:
        raise ValueError("Expected two chassis-fixed and two head-chain cameras")
    return list(order)
