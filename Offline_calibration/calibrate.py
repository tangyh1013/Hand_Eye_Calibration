"""Offline wrist intrinsics and eye-in-hand calibration from simulation PNGs."""

import argparse
from datetime import datetime, timezone
import json
from pathlib import Path

import cv2
import numpy as np
import scipy

from dataset import detect_corners, load_simulation, sha256
from geometry import inverse, pose_error
from hand_eye import refine_hand_eye
from intrinsics import calibrate_intrinsics, radial_validation

HERE = Path(__file__).resolve().parent
DEFAULT_PLAN = (
    HERE.parent / "output/sim/Wrist_calibration/artifacts/calibration_motion/trajectory.json"
)
# Gates are fixed before evaluation, in pixels/mm/degrees; no validation tuning.
QUALITY_LIMITS = {
    "max_pnp_rms_px": 1.0,
    "max_robot_projection_rms_px": 2.0,
    "max_board_translation_mm": 5.0,
    "max_board_rotation_deg": 1.0,
}


def write_json(path, value):
    Path(path).write_text(
        json.dumps(value, indent=2, allow_nan=False, default=lambda v: v.tolist())
        + "\n"
    )


def summarize(records):
    return {
        "count": len(records),
        "pnp_reprojection_rms_px": float(
            np.sqrt(np.mean([r["pnp_rms_px"] ** 2 for r in records]))
        ),
        "max_pnp_rms_px": max(r["pnp_rms_px"] for r in records),
        "robot_projection_rms_px": float(
            np.sqrt(np.mean([r["robot_projection_rms_px"] ** 2 for r in records]))
        ),
        "max_robot_projection_rms_px": max(
            r["robot_projection_rms_px"] for r in records
        ),
        "max_board_translation_mm": max(
            r["board_consistency"]["translation_mm"] for r in records
        ),
        "max_board_rotation_deg": max(
            r["board_consistency"]["rotation_deg"] for r in records
        ),
    }


def quality_failures(metrics):
    return [
        f"{key}={metrics[key]:.6g} exceeds {limit}"
        for key, limit in QUALITY_LIMITS.items()
        if not np.isfinite(metrics[key]) or metrics[key] > limit
    ]


def calibrate_side(frames, points, image_size, model):
    """No nominal optical pose, nominal K or nominal board pose enters here."""
    fit = [f for f in frames if f.use == "fit"]
    validation = [f for f in frames if f.use == "validation"]
    if len(fit) < 31 or len(validation) < 3:
        raise ValueError(
            "Require >30 fitting images and >=3 independent validation images per wrist"
        )
    if len({f.gripper_frame for f in frames}) != 1:
        raise ValueError("Mixed gripper reference frames")
    camera, poses, intrinsic_rms = calibrate_intrinsics(
        points, [f.corners for f in fit], image_size, model
    )
    radial = radial_validation(camera, points, poses)
    X, B, diagnostics = refine_hand_eye(
        camera, points, [f.T_base_gripper for f in fit], [f.corners for f in fit], poses
    )
    # Held-out frames enter only now, after ALL parameters have been fitted.
    pose_by_id = dict(zip([f.id for f in fit], poses))
    for f in validation:
        pose_by_id[f.id] = camera.solve_board_pose(points, f.corners)
    records = []
    for f in frames:
        C = pose_by_id[f.id]
        predicted_pose = inverse(f.T_base_gripper @ X) @ B
        if (
            np.min((points @ predicted_pose[:3, :3].T + predicted_pose[:3, 3])[:, 2])
            <= 0
        ):
            raise ValueError(f"{f.id}: robot-predicted board lies behind the camera")
        pnp_pixels = camera.project(points, C)
        robot_pixels = camera.project(points, predicted_pose)
        records.append(
            {
                "id": f.id,
                "use": f.use,
                "image_path": str(f.image_path),
                "image_sha256": f.image_sha256,
                "T_base_gripper": f.T_base_gripper,
                "T_camera_board": C,
                "T_base_camera": f.T_base_gripper @ X,
                "board_consistency": pose_error(f.T_base_gripper @ X @ C, B),
                "pnp_rms_px": float(
                    np.sqrt(np.mean(np.sum((pnp_pixels - f.corners) ** 2, axis=1)))
                ),
                "robot_projection_rms_px": float(
                    np.sqrt(np.mean(np.sum((robot_pixels - f.corners) ** 2, axis=1)))
                ),
                "detected_corners_px": f.corners,
                "robot_projected_corners_px": robot_pixels,
            }
        )
    metrics = {
        split: summarize([r for r in records if r["use"] == split])
        for split in ("fit", "validation")
    }
    failures = [
        f"{split}: {message}"
        for split in metrics
        for message in quality_failures(metrics[split])
    ]
    return {
        "format": "wrist_offline_calibration_v1",
        "side": frames[0].side,
        "simulation_only": True,
        "hardware_validated": False,
        "camera_model": model,
        "image_size_wh": image_size,
        "K": camera.K,
        "D": camera.D,
        "distortion_order": ["k1", "k2", "k3", "k4"]
        if model == "fisheye"
        else ["k1", "k2", "p1", "p2", "k3"],
        "gripper_frame": frames[0].gripper_frame,
        "transform_convention": "T_A_B maps B coordinates to A; translation in metres",
        "optical_axes": "X right, Y down, Z forward",
        "board_frame": "inner-grid centre; X columns, Y rows in detected order; 180-degree label gauge possible",
        "T_gripper_camera": X,
        "T_camera_gripper": inverse(X),
        "T_base_board": B,
        "intrinsic_fit_rms_px": intrinsic_rms,
        "radial_domain_check": radial,
        "hand_eye_diagnostics": diagnostics,
        "metrics": metrics,
        "quality_limits": QUALITY_LIMITS,
        "quality_passed": not failures,
        "quality_failures": failures,
        "frames": records,
    }


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--plan", type=Path, default=DEFAULT_PLAN)
    parser.add_argument(
        "--image-root",
        type=Path,
        help="Root resolving the simulation manifest's image paths",
    )
    parser.add_argument("--side", choices=("left", "right", "both"), default="both")
    parser.add_argument("--model", choices=("fisheye", "pinhole"), default="fisheye")
    parser.add_argument(
        "--output",
        type=Path,
        help="New output directory; never overwrite a calibration",
    )
    args = parser.parse_args(argv)
    output = (
        args.output
        or HERE.parent
        / "output/Offline_calibration"
        / datetime.now(timezone.utc).strftime("sim_%Y%m%dT%H%M%S_%fZ")
    ).resolve()
    output.mkdir(parents=True, exist_ok=False)
    try:
        frames, pattern, points = load_simulation(args.plan, args.image_root)
        if args.side != "both":
            frames = [f for f in frames if f.side == args.side]
        expected_sides = {"left", "right"} if args.side == "both" else {args.side}
        if {f.side for f in frames} != expected_sides:
            raise ValueError("The requested wrist has no capture images")
        size = detect_corners(frames, pattern)
        write_json(
            output / "observations.json",
            {
                "source_plan": str(args.plan.resolve()),
                "source_plan_sha256": sha256(args.plan),
                "image_size_wh": size,
                "inner_corners": pattern,
                "object_points_m": points,
                "frames": [
                    {
                        "id": f.id,
                        "side": f.side,
                        "use": f.use,
                        "image_sha256": f.image_sha256,
                        "corners_px": f.corners,
                        "T_base_gripper": f.T_base_gripper,
                    }
                    for f in frames
                ],
            },
        )
        results = {}
        for side in ("left", "right"):
            selected = [f for f in frames if f.side == side]
            if not selected:
                continue
            print(f"[{side}] fitting intrinsics and hand-eye", flush=True)
            results[side] = calibrate_side(selected, points, size, args.model)
            write_json(output / f"{side}_calibration.json", results[side])
        # Truth is loaded separately only AFTER fitting and validation are complete.
        from simulation_check import compare_simulation
        from reporting import write_report

        truth = compare_simulation(args.plan, results)
        write_json(output / "simulation_comparison.json", truth)
        passed = all(r["quality_passed"] for r in results.values()) and all(
            t["hand_eye_reference_passed"] for t in truth.values()
        )
        summary = {
            "status": "pass" if passed else "fail",
            "simulation_only": True,
            "source_plan": str(args.plan.resolve()),
            "source_plan_sha256": sha256(args.plan),
            "software": {
                "opencv": cv2.__version__,
                "numpy": np.__version__,
                "scipy": scipy.__version__,
            },
            "model": args.model,
            "board": {
                "inner_corners": pattern,
                "square_size_m": float(np.linalg.norm(points[1] - points[0])),
            },
            "results": {
                side: {
                    "quality_passed": r["quality_passed"],
                    "quality_failures": r["quality_failures"],
                    "metrics": r["metrics"],
                }
                for side, r in results.items()
            },
            "simulation_comparison": truth,
        }
        write_json(output / "summary.json", summary)
        write_report(output, results, summary)
        print(f"[{summary['status']}] {output}", flush=True)
        return 0 if passed else 1
    except Exception as exc:
        write_json(output / "failure.json", {"status": "failed", "error": str(exc)})
        raise


if __name__ == "__main__":
    raise SystemExit(main())
