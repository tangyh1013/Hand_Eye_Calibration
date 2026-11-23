"""Park-style AX=XB solution using observed robot and board poses only."""

from itertools import combinations

import numpy as np
from scipy.spatial.transform import Rotation
from scipy.optimize import least_squares

from geometry import from_vector, inverse, mean_pose, pose_vector, transform


def solve_hand_eye(grippers, boards):
    """Return T_gripper_camera from T_base_gripper and T_camera_board."""
    if len(grippers) != len(boards) or len(grippers) < 3:
        raise ValueError("At least three paired poses are required")
    pairs = [
        (inverse(grippers[j]) @ grippers[i], boards[j] @ inverse(boards[i]))
        for i, j in combinations(range(len(grippers)), 2)
    ]
    alpha = Rotation.from_matrix(np.array([a[:3, :3] for a, _ in pairs])).as_rotvec()
    beta = Rotation.from_matrix(np.array([b[:3, :3] for _, b in pairs])).as_rotvec()
    excitation = np.linalg.svd(alpha, compute_uv=False)
    if excitation[0] < 0.1 or excitation[1] < max(0.01, 0.01 * excitation[0]):
        raise ValueError(
            "Degenerate hand-eye data: rotate about at least two nonparallel axes"
        )
    u, _, vt = np.linalg.svd(alpha.T @ beta)
    rotation = u @ np.diag([1, 1, np.linalg.det(u @ vt)]) @ vt
    lhs = np.concatenate([a[:3, :3] - np.eye(3) for a, _ in pairs])
    rhs = np.concatenate([rotation @ b[:3, 3] - a[:3, 3] for a, b in pairs])
    translation, _, rank, singular = np.linalg.lstsq(lhs, rhs, rcond=None)
    if rank != 3 or singular[-1] / singular[0] < 1e-3:
        raise ValueError("Degenerate hand-eye translation system")
    return transform(rotation, translation), {
        "method": "Park rotation logarithms + SVD; linear translation",
        "motion_rotation_singular_values": excitation.tolist(),
        "translation_system_singular_values": singular.tolist(),
        "relative_motion_pairs": len(pairs),
    }


def refine_hand_eye(camera, points, grippers, pixels, board_poses):
    """Fit X and one fixed board B with K,D fixed; use fitting images only."""
    initial, diagnostics = solve_hand_eye(grippers, board_poses)
    board = mean_pose([g @ initial @ c for g, c in zip(grippers, board_poses)])

    def residual(values):
        X, B = from_vector(values[:6]), from_vector(values[6:])
        return np.concatenate(
            [
                (camera.project(points, inverse(g @ X) @ B) - uv).ravel()
                for g, uv in zip(grippers, pixels)
            ]
        )

    start = np.r_[pose_vector(initial), pose_vector(board)]
    fit = least_squares(
        residual,
        start,
        loss="soft_l1",
        f_scale=0.5,
        x_scale="jac",
        max_nfev=200,
        ftol=1e-10,
        xtol=1e-10,
        gtol=1e-8,
    )
    if not fit.success or not np.isfinite(fit.x).all():
        raise ValueError("Hand-eye reprojection refinement did not converge")
    diagnostics.update(
        {
            "refinement": "fixed intrinsics, jointly estimate T_gripper_camera and fixed T_base_board",
            "loss": "soft_l1",
            "loss_scale_px": 0.5,
            "initial_robot_projection_rms_px": float(
                np.sqrt(np.mean(residual(start) ** 2) * 2)
            ),
            "final_robot_projection_rms_px": float(
                np.sqrt(np.mean(residual(fit.x) ** 2) * 2)
            ),
            "optimizer_evaluations": fit.nfev,
        }
    )
    return from_vector(fit.x[:6]), from_vector(fit.x[6:]), diagnostics
