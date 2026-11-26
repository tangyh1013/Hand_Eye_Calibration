"""Recheck the saved right-arm path, native images, hashes and coverage timeline."""

from pathlib import Path
import sys

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

import argparse
import json

import cv2
import mujoco
import numpy as np

from sim.Head_calibration.head_camera_scene import EYES, HEIGHT, WIDTH
from sim.Head_calibration.head_camera_motion import HeadMotion, SceneChecks
from sim.Head_calibration.aligned_head_scene import (
    AlignedMotion,
    AlignedChecks,
    DEFAULT_ALIGNED_TRAJECTORY,
)
from sim.Head_calibration.head_camera_coverage import CoverageTimeline
from sim.Head_calibration.head_camera_site_limits import (
    DEFAULT_TRAJECTORY,
    SITE_CONSTRAINTS,
    apply_site_limits,
)
from sim.Head_calibration.plan_head_camera_motion import (
    detect_target,
    digest,
    verify_path,
    transform,
)
from sim.Head_calibration.head_extrinsic_motion import (
    DEFAULT_EXTRINSIC_TRAJECTORY, EXTRINSIC_RULES, ExtrinsicChecks, motion_excitation,
)

ROOT = Path(__file__).resolve().parent


def recheck_native_target(frame, expected):
    detection = detect_target(frame, expected)
    if detection is not None:
        return detection, "original_roi"
    # A hard rendered shadow can defeat the legacy detector. Retry the same
    # native pixels with explicit normalization/accuracy flags, retaining the
    # exact 88-unique-corner and 2 px gates. Do not substitute predicted corners.
    lower = np.maximum(0, np.floor(expected.min(0) - 45).astype(int))
    upper = np.minimum([WIDTH, HEIGHT], np.ceil(expected.max(0) + 46).astype(int))
    gray = cv2.cvtColor(frame, cv2.COLOR_RGB2GRAY)
    found, corners = cv2.findChessboardCornersSB(
        gray[lower[1] : upper[1], lower[0] : upper[0]],
        (11, 8),
        flags=cv2.CALIB_CB_NORMALIZE_IMAGE
        | cv2.CALIB_CB_ACCURACY
        | cv2.CALIB_CB_EXHAUSTIVE,
    )
    if not found:
        return None, "normalized_accurate_roi"
    corners = corners.reshape(-1, 2) + lower
    distances = np.linalg.norm(expected[:, None] - corners[None], axis=2)
    nearest = distances.argmin(1)
    if len(set(nearest)) != 88 or distances.min(1).max() > 2.0:
        return None, "normalized_accurate_roi"
    return {
        "count": 88,
        "max_error_px": float(distances.min(1).max()),
        "detected_corners_px": corners[nearest].tolist(),
    }, "normalized_accurate_roi"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--trajectory",
        type=Path,
        default=DEFAULT_EXTRINSIC_TRAJECTORY
        if DEFAULT_EXTRINSIC_TRAJECTORY.exists()
        else DEFAULT_ALIGNED_TRAJECTORY
        if DEFAULT_ALIGNED_TRAJECTORY.exists()
        else DEFAULT_TRAJECTORY,
    )
    args = parser.parse_args()
    root = args.trajectory.parent
    plan = json.loads(args.trajectory.read_text())
    model = mujoco.MjModel.from_xml_path(str(root / plan["scene"]))
    aligned = plan.get("format") == "sw1_right_arm_head_calibration_aligned_v1"
    extrinsic = plan.get("calibration_task") == "head_extrinsic_only"
    motion = (AlignedMotion if aligned else HeadMotion)(args.trajectory, model)
    for path, expected in plan["source_hashes"].items():
        if digest(path) != expected:
            raise ValueError(f"Scene source changed: {path}")
    checks = (
        (ExtrinsicChecks if extrinsic else AlignedChecks)(model, mujoco.MjData(model), motion.profile)
        if aligned
        else SceneChecks(model, mujoco.MjData(model))
    )
    if "site_constraints" in plan:
        if plan["site_constraints"] != SITE_CONSTRAINTS:
            raise ValueError(
                "Trajectory site constraints differ from this installation"
            )
        apply_site_limits(checks)
    path_report = verify_path(plan["segments"], checks)
    captures = plan["captures"]
    if len({c["id"] for c in captures}) != len(captures):
        raise ValueError("Duplicate capture identifiers")
    for segment, end in zip(plan["segments"], motion.ends):
        if segment["capture"] is not None:
            np.testing.assert_allclose(
                segment["capture"]["qpos"], segment["target_qpos"]
            )
            np.testing.assert_allclose(segment["capture"]["time_s"], end)
    count = 0
    detection_retries = []
    wrist_poses = []
    for capture in captures:
        q, _, _ = motion.sample(capture["time_s"])
        np.testing.assert_allclose(q, capture["qpos"], atol=1e-9)
        point = checks.capture(q)
        if point is None:
            raise ValueError(f"Invalid capture pose: {capture['id']}")
        if extrinsic:
            if plan["generation"]["planning_rules"] != EXTRINSIC_RULES:
                raise ValueError("Extrinsic quality rules changed")
            wrist = np.linalg.solve(
                transform(checks.data, "body_face"), transform(checks.data, "r_wrist")
            )
            np.testing.assert_allclose(wrist, capture["T_body_face_r_wrist"], atol=1e-10)
            if capture["use"] == "fit":
                wrist_poses.append(wrist)
        for eye in EYES:
            view = capture["views"][eye]
            image = root / view["image"]
            if digest(image) != view["image_sha256"]:
                raise ValueError(f"Image changed: {image}")
            frame = cv2.cvtColor(cv2.imread(str(image)), cv2.COLOR_BGR2RGB)
            expected = point["metrics"][eye]["corners"]
            detection, method = (
                recheck_native_target(frame, expected)
                if aligned
                else (detect_target(frame, expected), "original_roi")
            )
            if frame.shape != (HEIGHT, WIDTH, 3) or detection is None:
                raise ValueError(f"Native image corner verification failed: {image}")
            if method != "original_roi":
                detection_retries.append(
                    {
                        "id": capture["id"],
                        "eye": eye,
                        "method": method,
                        "max_error_px": detection["max_error_px"],
                    }
                )
            count += 1
    timeline = CoverageTimeline(root, captures)
    timeline.update(motion.duration)
    statistics = {}
    for eye in EYES:
        counts = timeline.counts[eye]
        np.testing.assert_array_equal(
            counts, np.load(root / f"coverage_counts_{eye}.npy")
        )
        np.testing.assert_array_equal(
            timeline.corner_counts[eye],
            np.load(root / f"corner_coverage_counts_{eye}.npy"),
        )
        np.testing.assert_allclose(
            (timeline.corner_counts[eye] > 0).mean(),
            plan["statistics"][eye]["fit_corner_hull_union_fraction"],
        )
        pixels = int((counts > 0).sum())
        if pixels != plan["statistics"][eye]["fit_board_union_pixels"]:
            raise ValueError(f"Coverage count mismatch for {eye}")
        statistics[eye] = {
            "covered_pixels": pixels,
            "fraction": pixels / (WIDTH * HEIGHT),
            "corner_hull_fraction": float((timeline.corner_counts[eye] > 0).mean()),
        }
    timeline.update(0)
    if any(
        c.any() for c in [*timeline.counts.values(), *timeline.corner_counts.values()]
    ):
        raise ValueError("Restart did not clear coverage")
    report = {
        "passed": True,
        "real_aligned_simulation": aligned,
        "joint_names": plan["joint_names"],
        "path": path_report,
        "native_images_with_88_corners": count,
        "detection_retries": detection_retries,
        "coverage": statistics,
        "coverage_definition": "fraction includes plate margins; corner_hull_fraction uses detected inner corners; both divide by the full image",
        "coverage_restart_checked": True,
    }
    if extrinsic:
        report["extrinsic_excitation"] = motion_excitation(wrist_poses)
        if not report["extrinsic_excitation"]["multi_axis_excitation_passed"]:
            raise ValueError("Insufficient fitting pose excitation")
    (root / "replay_verification.json").write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
