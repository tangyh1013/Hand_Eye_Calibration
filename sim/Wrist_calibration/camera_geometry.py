"""Fixed nominal optical mounting and board-facing constraints (no renderer)."""

import numpy as np

GEOMETRY_REVISION = "board_facing_v3_cumulative"
FOV_HVD_DEG = (161.0, 129.0, 197.0)
# Columns: image right, image down, optical forward in the housing frame.
# The mesh lens protrudes along -Z. Sensor roll and optical centre remain estimates.
OPTICAL_TO_HOUSING = np.array([[0, -1, 0], [-1, 0, 0], [0, 0, -1]], dtype=float)
LENS_POSITION = {"left": [0, -0.056114, -0.016], "right": [0, 0.056114, -0.016]}
VIEW_CONSTRAINTS = {
    "max_board_center_off_axis_deg": 60.0,
    "min_optical_elevation_deg": -30.0,
    "max_optical_elevation_deg": 35.0,
    "max_abs_image_roll_deg": 70.0,
    "min_camera_to_board_center_m": 0.50,
    "max_camera_to_board_center_m": 0.95,
    "applies_to": "both cameras throughout all sampled movement and capture stops",
}


def camera_assumptions(width=640, height=480):
    return {
        "resolution": [width, height],
        "nominal_fov_hvd_deg": list(FOV_HVD_DEG),
        "projection": "r(theta)=theta*(1+k*theta^2), k fitted to nominal H/V/D FOV",
        "lens_position_in_housing_m": LENS_POSITION,
        "rotation_housing_from_optical": OPTICAL_TO_HOUSING.tolist(),
        "hand_geometry_hidden_in_images": True,
        "measured_output_intrinsics": False,
        "measured_optical_mounting": False,
    }


def validate_manifest(plan):
    if plan.get("geometry_revision") != GEOMETRY_REVISION:
        raise ValueError(f"Obsolete camera trajectory; regenerate {GEOMETRY_REVISION}")
    resolution = (1632, 1264) if plan.get("calibration_task") == "wrist_extrinsic_only" else (640, 480)
    if plan.get("camera_assumptions") != camera_assumptions(*resolution):
        raise ValueError(
            "Trajectory does not match the current fixed camera mounting/projection"
        )
    if plan.get("view_constraints") != VIEW_CONSTRAINTS:
        raise ValueError("Trajectory must retain the board-facing constraints")


def view_metrics(position, rotation, board_center):
    toward = np.asarray(board_center) - position
    distance = float(np.linalg.norm(toward))
    if not np.isfinite(distance) or distance <= 0:
        raise ValueError("Invalid camera/board separation")
    axis = rotation[:, 2]
    return {
        "board_center_off_axis_deg": float(
            np.rad2deg(np.arccos(np.clip(toward @ axis / distance, -1, 1)))
        ),
        "optical_elevation_deg": float(np.rad2deg(np.arcsin(np.clip(axis[2], -1, 1)))),
        "image_roll_deg": float(
            np.rad2deg(np.arctan2(-rotation[2, 0], -rotation[2, 1]))
        ),
        "camera_to_board_center_m": distance,
    }


def require_board_facing(position, rotation, board_center, margin_deg=0):
    metrics = view_metrics(position, rotation, board_center)
    c = VIEW_CONSTRAINTS
    if not (
        metrics["board_center_off_axis_deg"]
        <= c["max_board_center_off_axis_deg"] - margin_deg
        and c["min_optical_elevation_deg"] + margin_deg
        <= metrics["optical_elevation_deg"]
        <= c["max_optical_elevation_deg"] - margin_deg
        and abs(metrics["image_roll_deg"]) <= c["max_abs_image_roll_deg"] - margin_deg
        and c["min_camera_to_board_center_m"]
        <= metrics["camera_to_board_center_m"]
        <= c["max_camera_to_board_center_m"]
    ):
        raise ValueError(f"Camera is not facing the board: {metrics}")
    return metrics
