"""Post-fit audit against simulator assumptions; never imported by the solver."""

import json
from pathlib import Path

import numpy as np
from scipy.optimize import brentq

from geometry import inverse, pose_error, transform

REFERENCE_LIMITS = {"translation_mm": 2.0, "rotation_deg": 0.5}


def compare_simulation(plan_path, results):
    source = json.loads(Path(plan_path).read_text())
    board = transform(
        source["board"]["rotation_world_from_board"], source["board"]["center_base_m"]
    )
    h, v, d = np.deg2rad(source["camera_assumptions"]["nominal_fov_hvd_deg"]) / 2

    def radius(angle, k):
        return angle * (1 + k * angle**2)

    coefficient = brentq(
        lambda k: radius(d, k) ** 2 - radius(h, k) ** 2 - radius(v, k) ** 2, 0, 1
    )
    width, height = source["camera_assumptions"]["resolution"]
    K = np.array(
        [
            [width / (2 * radius(h, coefficient)), 0, (width - 1) / 2],
            [0, height / (2 * radius(v, coefficient)), (height - 1) / 2],
            [0, 0, 1],
        ]
    )
    output = {}
    for side, result in results.items():
        captures = [
            s["capture"]
            for s in source["segments"]
            if s["side"] == side and s["capture"]
        ]
        references = [
            inverse(np.array(c["T_base_gripper_planned"]))
            @ np.array(c["T_base_optical_nominal"])
            for c in captures
        ]
        if not all(np.allclose(X, references[0], atol=1e-9) for X in references):
            raise ValueError("Simulator camera is not rigidly fixed to the gripper")
        error = pose_error(np.asarray(result["T_gripper_camera"]), references[0])
        estimated_board = np.asarray(result["T_base_board"])
        # An unmarked rectangular grid has two possible in-plane axis labellings.
        options = [
            pose_error(estimated_board, board @ flip)
            for flip in (np.eye(4), np.diag([-1.0, -1.0, 1.0, 1.0]))
        ]
        alignment = int(np.argmin([e["rotation_deg"] for e in options]))
        output[side] = {
            "role": "post-fit evaluation only; simulator values are not supplied to calibration",
            "T_gripper_camera_reference": references[0],
            "hand_eye_error": error,
            "hand_eye_reference_limits": REFERENCE_LIMITS,
            "hand_eye_reference_passed": all(
                error[k] <= limit for k, limit in REFERENCE_LIMITS.items()
            ),
            "T_base_board_reference": board,
            "board_error_raw_axis_labels": options[0],
            "board_axis_label_rotation_deg": alignment * 180,
            "board_error_equivalent_axis_labels": options[alignment],
            "nominal_fisheye_K": K,
            "nominal_fisheye_D": [coefficient, 0.0, 0.0, 0.0],
        }
        if result["camera_model"] == "fisheye":
            fitted_K = np.asarray(result["K"])
            output[side]["intrinsic_error"] = {
                "fx_relative_percent": float(100 * (fitted_K[0, 0] / K[0, 0] - 1)),
                "fy_relative_percent": float(100 * (fitted_K[1, 1] / K[1, 1] - 1)),
                "cx_px": float(fitted_K[0, 2] - K[0, 2]),
                "cy_px": float(fitted_K[1, 2] - K[1, 2]),
            }
    return output
