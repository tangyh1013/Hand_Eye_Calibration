"""Quality and pose diversity for fixed-intrinsic, head eye-to-hand capture."""

from pathlib import Path

import numpy as np
from scipy.spatial.transform import Rotation

from sim.Head_calibration.aligned_head_scene import AlignedChecks
from sim.Head_calibration.head_camera_scene import WIDTH, HEIGHT

DEFAULT_EXTRINSIC_TRAJECTORY = (
    Path(__file__).resolve().parents[2]
    / "output/sim/Head_calibration/artifacts/head_extrinsic_right_20261126/trajectory.json"
)
EXTRINSIC_RULES = {
    "minimum_corner_spacing_px": 10.0,
    "maximum_incidence_deg": 45.0,
    "observed_envelope_margin_px": 64.0,
    "inner_corner_image_margin_fraction": 0.15,
    "minimum_distance_m": 0.20,
    "maximum_distance_m": 0.40,
    "position_diversity_scale_m": 0.08,
    "rotation_diversity_scale_rad": float(np.deg2rad(20)),
}


class ExtrinsicChecks(AlignedChecks):
    """Keep the board clear and away from image edges; retain all collision gates."""

    def capture(self, q, full=True):
        point = super().capture(q, full=False)
        if point is None:
            return None
        rules = EXTRINSIC_RULES
        margin = np.array([WIDTH, HEIGHT]) * rules["inner_corner_image_margin_fraction"]
        for view in point["metrics"].values():
            if (
                not rules["minimum_distance_m"] <= view["distance_m"] <= rules["maximum_distance_m"]
                or view["incidence_deg"] > rules["maximum_incidence_deg"]
                or view["min_corner_spacing_px"] < rules["minimum_corner_spacing_px"]
                or view["validated_region_clearance_px"] < rules["observed_envelope_margin_px"]
                or np.any(view["corners"] < margin)
                or np.any(view["corners"] > np.array([WIDTH, HEIGHT]) - margin)
            ):
                return None
        # Parent full check restores the pose, tests solid geometry and rays to
        # every corner in both cameras. No silhouette-only visibility shortcut.
        return super().capture(q, full=True) if full else point


def pose_features(points):
    """Chordal rotation distance includes board roll as well as its normal."""
    return np.asarray([
        np.r_[
            p["position"] / EXTRINSIC_RULES["position_diversity_scale_m"],
            p["rotation"].ravel()
            / (np.sqrt(2) * EXTRINSIC_RULES["rotation_diversity_scale_rad"]),
        ]
        for p in points
    ])


def motion_excitation(poses):
    """Geometric diagnostics only; no pixels, intrinsics, or calibration solve.

    Pairwise relative wrist rotations constrain the hand-eye translation via
    (R_ij - I). Single-axis rotation leaves a null direction. At least two
    nonparallel axes are needed; positional span is reported independently.
    """
    poses = np.asarray(poses, float)
    if poses.ndim != 3 or poses.shape[1:] != (4, 4) or len(poses) < 3:
        raise ValueError("Need at least three wrist SE(3) poses")
    if not np.isfinite(poses).all():
        raise ValueError("Wrist poses must be finite")
    relative = np.array([
        a[:3, :3].T @ b[:3, :3]
        for i, a in enumerate(poses) for b in poses[i + 1:]
    ])
    vectors = Rotation.from_matrix(relative).as_rotvec()
    scale = np.sqrt(len(relative))
    axes = np.linalg.svd(vectors / scale, compute_uv=False)
    system = np.linalg.svd((relative - np.eye(3)).reshape(-1, 3) / scale, compute_uv=False)
    ratio = float(axes[1] / axes[0]) if axes[0] > 1e-10 else 0.0
    rank = int(np.count_nonzero(system > 1e-6))
    return {
        "pose_count": len(poses),
        "pair_count": len(relative),
        "wrist_position_span_m": np.ptp(poses[:, :3, 3], axis=0).tolist(),
        "max_relative_rotation_deg": float(np.rad2deg(np.linalg.norm(vectors, axis=1).max())),
        "rotation_vector_singular_values_rad": axes.tolist(),
        "second_to_first_rotation_axis_ratio": ratio,
        "translation_constraint_singular_values": system.tolist(),
        "translation_constraint_rank": rank,
        "multi_axis_excitation_passed": bool(rank == 3 and ratio >= 0.2 and system[-1] >= 0.1),
        "interpretation": "geometric excitation check, not an accuracy estimate or full observability proof",
    }
