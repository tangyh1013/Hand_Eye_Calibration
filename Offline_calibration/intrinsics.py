"""Pixel-based intrinsic calibration and per-image board pose estimation."""

from dataclasses import dataclass

import cv2
import numpy as np
from scipy.optimize import least_squares

from geometry import from_vector, pose_vector, transform


@dataclass
class Camera:
    model: str
    K: np.ndarray
    D: np.ndarray
    image_size: tuple

    def project(self, points, T_camera_board):
        rvec = cv2.Rodrigues(T_camera_board[:3, :3])[0]
        function = (
            cv2.fisheye.projectPoints if self.model == "fisheye" else cv2.projectPoints
        )
        pixels, _ = function(
            np.asarray(points, dtype=float).reshape(1, -1, 3),
            rvec,
            T_camera_board[:3, 3],
            self.K,
            self.D,
        )
        return pixels.reshape(-1, 2)

    def solve_board_pose(self, points, pixels):
        # solvePnP expects pinhole rays; distortion is removed exactly once.
        observations = np.asarray(pixels, dtype=float).reshape(1, -1, 2)
        if self.model == "fisheye":
            observations = cv2.fisheye.undistortPoints(observations, self.K, self.D)
            K, D = np.eye(3), None
        else:
            K, D = self.K, self.D
        ok, rvec, tvec = cv2.solvePnP(
            np.asarray(points, dtype=float),
            observations,
            K,
            D,
            flags=cv2.SOLVEPNP_ITERATIVE,
        )
        if not ok:
            raise ValueError("Board pose estimation failed")
        initial = transform(cv2.Rodrigues(rvec)[0], tvec)
        fit = least_squares(
            lambda v: (self.project(points, from_vector(v)) - pixels).ravel(),
            pose_vector(initial),
            method="lm",
            max_nfev=120,
        )
        pose = from_vector(fit.x)
        depth = (points @ pose[:3, :3].T + pose[:3, 3])[:, 2]
        if not fit.success or not np.isfinite(fit.x).all() or np.min(depth) <= 0:
            raise ValueError("Invalid or unconverged board pose")
        return pose


def calibrate_intrinsics(points, image_points, image_size, model="fisheye"):
    if model not in ("fisheye", "pinhole") or len(image_points) < 3:
        raise ValueError("Choose fisheye/pinhole with at least three board views")
    # Row vectors work in both OpenCV 4 and 5 (5 changed the numpy vector layout).
    objects = [np.asarray(points, dtype=np.float64).reshape(1, -1, 3)] * len(
        image_points
    )
    images = [np.asarray(p, dtype=np.float64).reshape(1, -1, 2) for p in image_points]
    if model == "fisheye":
        namespace = cv2.fisheye if hasattr(cv2.fisheye, "CALIB_FIX_SKEW") else cv2
        flags = (
            namespace.CALIB_RECOMPUTE_EXTRINSIC
            | namespace.CALIB_FIX_SKEW
            | namespace.CALIB_CHECK_COND
        )
        rms, K, D, rotations, translations = cv2.fisheye.calibrate(
            objects,
            images,
            image_size,
            np.eye(3),
            np.zeros(4),
            flags=flags,
            criteria=(cv2.TERM_CRITERIA_COUNT | cv2.TERM_CRITERIA_EPS, 150, 1e-9),
        )
    else:
        rms, K, D, rotations, translations = cv2.calibrateCamera(
            [p.astype(np.float32) for p in objects],
            [p.astype(np.float32) for p in images],
            image_size,
            None,
            None,
            criteria=(cv2.TERM_CRITERIA_COUNT | cv2.TERM_CRITERIA_EPS, 150, 1e-9),
        )
    if (
        not np.isfinite(np.r_[rms, K.ravel(), D.ravel()]).all()
        or min(K[0, 0], K[1, 1]) <= 0
    ):
        raise ValueError("Non-finite or nonphysical intrinsic fit")
    camera = Camera(model, K, D.reshape(-1), image_size)
    poses = [transform(cv2.Rodrigues(r)[0], t) for r, t in zip(rotations, translations)]
    return camera, poses, float(rms)


def radial_validation(camera, points, poses):
    """Check the fitted lens is invertible on the observed angular domain."""
    optical = np.concatenate([points @ T[:3, :3].T + T[:3, 3] for T in poses])
    if np.min(optical[:, 2]) <= 0:
        raise ValueError(
            "This solver requires detected corners in the front hemisphere"
        )
    theta = np.arctan2(np.linalg.norm(optical[:, :2], axis=1), optical[:, 2])
    maximum = float(theta.max())
    if camera.model == "fisheye":
        grid = np.linspace(0, maximum, 1000)
        derivative = np.ones_like(grid)
        for i, k in enumerate(camera.D):
            derivative += (2 * i + 3) * k * grid ** (2 * i + 2)
        if derivative.min() <= 0:
            raise ValueError("Non-monotonic fisheye fit within the observed field")
        minimum = float(derivative.min())
    else:
        radius = np.linspace(0, np.tan(maximum), 1000)
        k1, k2, _, _, k3 = camera.D
        derivative = 1 + 3 * k1 * radius**2 + 5 * k2 * radius**4 + 7 * k3 * radius**6
        if derivative.min() <= 0:
            raise ValueError(
                "Non-monotonic pinhole radial fit within the observed field"
            )
        minimum = float(derivative.min())
    return {
        "max_observed_corner_angle_deg": float(np.rad2deg(maximum)),
        "minimum_radial_derivative": minimum,
        "domain": "observed corners only; unobserved image edges are not validated",
    }
