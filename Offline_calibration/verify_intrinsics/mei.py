"""Fixed Mei/unified projection and per-view board pose, never intrinsic fitting.

Model and coefficient order: https://docs.opencv.org/4.x/d3/ddc/group__ccalib.html
Equations checked against OpenCV's omnidir.cpp projectPoints/undistortPoints:
https://github.com/opencv/opencv_contrib/blob/4.x/modules/ccalib/src/omnidir.cpp
"""

from dataclasses import dataclass
import cv2
import numpy as np
from scipy.optimize import least_squares


@dataclass(frozen=True)
class MeiCamera:
    K: np.ndarray
    D: np.ndarray
    xi: float
    image_size: tuple

    def __post_init__(self):
        K, D = np.array(self.K, float, copy=True), np.array(self.D, float, copy=True).reshape(-1)
        if K.shape != (3, 3) or D.shape != (4,) or not np.isfinite(np.r_[K.ravel(), D, self.xi]).all():
            raise ValueError("Mei requires finite K(3x3), D=[k1,k2,p1,p2] and xi")
        if min(K[0, 0], K[1, 1]) <= 0 or not np.array_equal(K[2], [0, 0, 1]) or K[1, 0] != 0 or K[0, 1] != 0:
            raise ValueError("Expected zero-skew camera matrix with positive focal lengths")
        if len(self.image_size) != 2 or any(type(v) is not int or v <= 0 for v in self.image_size):
            raise ValueError("Image size must contain two positive integers")
        K.setflags(write=False); D.setflags(write=False)
        object.__setattr__(self, "K", K); object.__setattr__(self, "D", D)
        object.__setattr__(self, "image_size", tuple(self.image_size))

    @classmethod
    def from_record(cls, record):
        if record["model"] != "mei" or record["D_order"] != ["k1", "k2", "p1", "p2"]:
            raise ValueError("Wrong lens model or distortion coefficient order")
        intr = record["frame"]["intrinsics"]
        if any(intr[k] != 0 for k in ("k3", "k5", "k6")):
            raise ValueError("Nonzero reserved EEPROM coefficients: model semantics need confirmation")
        K = np.array([[intr['fx'], 0, intr['cx']], [0, intr['fy'], intr['cy']], [0, 0, 1]])
        D = np.array([intr[k] for k in record['D_order']])
        if not np.array_equal(K, record['K']) or not np.array_equal(D, record['D']) or intr['xi'] != record['xi']:
            raise ValueError("Factory fields disagree with exported K/D/xi")
        if [intr['width'], intr['height']] != record['image_size']:
            raise ValueError("Factory fields disagree with frame size")
        return cls(K, D, record['xi'], tuple(record['image_size']))

    def project_rays(self, points):
        points = np.asarray(points, float)
        denom = points[..., 2] + self.xi * np.linalg.norm(points, axis=-1)
        if not np.isfinite(points).all() or np.any(denom <= 1e-12):
            raise ValueError("Point outside the valid Mei projection branch")
        xy = points[..., :2] / denom[..., None]
        x, y = xy[..., 0], xy[..., 1]
        r2 = x*x + y*y
        k1, k2, p1, p2 = self.D
        radial = 1 + k1*r2 + k2*r2*r2
        distorted = np.stack((x*radial + 2*p1*x*y + p2*(r2 + 2*x*x),
                              y*radial + p1*(r2 + 2*y*y) + 2*p2*x*y), axis=-1)
        return distorted * [self.K[0, 0], self.K[1, 1]] + self.K[:2, 2]

    def project(self, points, pose):
        R = cv2.Rodrigues(np.asarray(pose[:3], float))[0]
        return self.project_rays(np.asarray(points) @ R.T + pose[3:])

    def rays(self, pixels):
        # This first step only removes Brown distortion on the Mei image plane.
        observed = np.asarray(pixels, float).reshape(1, -1, 2)
        criteria = (cv2.TERM_CRITERIA_COUNT | cv2.TERM_CRITERIA_EPS, 80, 1e-12)
        if hasattr(cv2, "undistortPointsIter"):
            xy = cv2.undistortPointsIter(observed, self.K, self.D.reshape(1, 4), None, None, criteria)
        else:  # OpenCV 5 merged the iterative API into undistortPoints.
            xy = cv2.undistortPoints(observed, self.K, self.D.reshape(1, 4), criteria=criteria)
        xy = xy.reshape(-1, 2)
        r2 = np.sum(xy*xy, axis=1)
        discriminant = 1 + (1 - self.xi*self.xi)*r2
        if np.any(discriminant < 0):
            raise ValueError("Pixel outside the valid Mei inverse branch")
        scale = (self.xi + np.sqrt(discriminant)) / (1 + r2)
        rays = np.c_[xy*scale[:, None], scale-self.xi]
        if not np.allclose(self.project_rays(rays), pixels, atol=1e-5, rtol=0):
            raise ValueError("Mei undistortion did not converge")
        return rays


def solve_pose(camera, points, pixels):
    """Try both IPPE planar solutions, then refine only six pose parameters."""
    points, pixels = np.asarray(points, float), np.asarray(pixels, float)
    rays = camera.rays(pixels)
    if np.any(rays[:, 2] <= 1e-6):
        raise ValueError("Board pose initialization requires front-hemisphere corners")
    normalized = rays[:, :2] / rays[:, 2:]
    ok, rotations, translations, _ = cv2.solvePnPGeneric(
        points.reshape(1, -1, 3), normalized.reshape(1, -1, 2), np.eye(3), None,
        flags=cv2.SOLVEPNP_IPPE)
    if not ok:
        raise ValueError("Planar pose initialization failed")
    solutions = []
    for r, t in zip(rotations, translations):
        initial = np.r_[r.ravel(), t.ravel()]
        try:
            fit = least_squares(lambda pose: (camera.project(points, pose)-pixels).ravel(),
                                initial, method='lm', max_nfev=250,
                                ftol=1e-10, xtol=1e-10, gtol=1e-10)
            R = cv2.Rodrigues(fit.x[:3])[0]
            depth = (points @ R.T + fit.x[3:])[:, 2]
            if fit.success and np.isfinite(fit.x).all() and depth.min() > 0:
                solutions.append((float(np.mean(fit.fun**2)), fit.x))
        except ValueError:
            continue
    if not solutions:
        raise ValueError("No valid converged positive-depth board pose")
    return min(solutions, key=lambda item: item[0])[1]


def corner_holdout_mask(pattern):
    x, y = np.meshgrid(np.arange(pattern[0]), np.arange(pattern[1]))
    return ((x+y) % 2 == 0).ravel()


def validate_view(camera, points, pixels, pattern):
    fit_mask = corner_holdout_mask(pattern)
    pose = solve_pose(camera, points, pixels)
    heldout_pose = solve_pose(camera, points[fit_mask], pixels[fit_mask])
    prediction = camera.project(points, pose)
    independent_prediction = camera.project(points, heldout_pose)
    errors = np.linalg.norm(prediction-pixels, axis=1)
    independent_errors = np.linalg.norm(independent_prediction-pixels, axis=1)
    return dict(pose_rvec_t_m=pose.tolist(), predicted_xy_px=prediction.tolist(),
                errors_px=errors.tolist(), rms_px=float(np.sqrt(np.mean(errors**2))),
                holdout_pose_rvec_t_m=heldout_pose.tolist(),
                holdout_predicted_xy_px=independent_prediction.tolist(),
                holdout_errors_px=independent_errors[~fit_mask].tolist(),
                holdout_rms_px=float(np.sqrt(np.mean(independent_errors[~fit_mask]**2))))
