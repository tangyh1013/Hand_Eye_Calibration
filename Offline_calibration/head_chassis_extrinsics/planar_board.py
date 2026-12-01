"""Camera-from-planar-board pose from detected correspondences; no task policy.

Detectors own image processing; callers own exposure timestamps and calibrated
camera/base/anchor relations. This source alone is not a global robot pose.
"""

import cv2
import numpy as np


class PlanarBoardPoseRejected(RuntimeError):
    """Expected image-quality rejection; the original anchor remains unchanged."""


def pose_candidates(record, K):
    """Same IPPE/positive-depth/front-face selection as the offline solver."""
    obj = np.asarray(record["object_points"], dtype=float)
    pixels = np.asarray(record["pixels"], dtype=float)
    ok, rotations, translations, _ = cv2.solvePnPGeneric(
        obj, pixels, K, None, flags=cv2.SOLVEPNP_IPPE
    )
    candidates = []

    def append_candidate(r, t):
        R = cv2.Rodrigues(r)[0]
        t = t.ravel()
        if not np.isfinite(R).all() or not np.isfinite(t).all():
            return
        if np.min((obj @ R.T + t)[:, 2]) <= 0 or np.dot(R[:, 2], t) >= 0:
            return
        uv = cv2.projectPoints(obj, r, t, K, None)[0].reshape(-1, 2)
        rms = float(np.sqrt(np.mean(np.sum((uv - pixels) ** 2, axis=1))))
        T = np.eye(4)
        T[:3, :3], T[:3, 3] = R, t
        candidates.append((rms, T))

    if ok:
        for r, t in zip(rotations, translations):
            append_candidate(r, t)
    if not candidates or min(c[0] for c in candidates) > 1.0:
        # Installed OpenCV IPPE can produce an invalid Rodrigues solution for an
        # exactly symmetric 180-degree board orientation. Homography-based
        # planar ITERATIVE initialization supplies an independent candidate.
        # https://docs.opencv.org/4.x/d5/d1f/calib3d_solvePnP.html
        ok, r, t = cv2.solvePnP(obj, pixels, K, None, flags=cv2.SOLVEPNP_ITERATIVE)
        if ok:
            append_candidate(r, t)
    candidates.sort(key=lambda value: value[0])
    return candidates


def estimate_pose(record, K):
    candidates = pose_candidates(record, K)
    if not candidates or candidates[0][0] > 1.0:
        raise PlanarBoardPoseRejected("Chassis board pose rejected")
    if len(candidates) > 1 and candidates[1][0] - candidates[0][0] < 0.05:
        raise PlanarBoardPoseRejected("Chassis board pose ambiguous")
    return candidates[0][1]
