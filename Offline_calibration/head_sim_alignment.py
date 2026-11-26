"""Fit a provisional head-camera/target model for simulation from real stops.

This uses measured wrist poses, fits only 'fit' observations, and evaluates the
reserved validation views without optimizing their poses. It is a planning
alignment, not a final metrological camera/robot calibration.
"""

from pathlib import Path
import sys

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import argparse
import hashlib
import json

import cv2
import numpy as np
from scipy.optimize import least_squares
from scipy.spatial.transform import Rotation

from sim.Head_calibration.head_camera_scene import (
    CORNER_LOCAL,
    EYES,
    WIDTH,
    HEIGHT,
    FisheyeProjection,
    build_scene,
    camera_pose,
)
from sim.Head_calibration.view_end_board_setup import board_mount
from sim.Head_calibration.aligned_head_scene import project_optical, profile_metadata


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def write_json(path, data):
    Path(path).write_text(json.dumps(data, indent=2, allow_nan=False) + "\n")


def predict_observation(row, profile):
    board = np.asarray(profile["T_wrist_board"])
    wrist = np.asarray(row["T_body_face_r_wrist"])
    camera = profile["cameras"][row["eye"]]
    T = np.asarray(camera["T_body_camera"])
    points = (CORNER_LOCAL @ board[:3, :3].T + board[:3, 3]) @ wrist[:3, :3].T + wrist[
        :3, 3
    ]
    return project_optical(
        (points - T[:3, 3]) @ T[:3, :3], np.asarray(camera["K"]), camera["D"]
    )


def order_corners(corners, expected):
    grid = np.asarray(corners).reshape(8, 11, 2)
    variants = [grid, grid[::-1, ::-1], grid[::-1], grid[:, ::-1]]
    errors = [np.mean((g.reshape(-1, 2) - expected) ** 2) for g in variants]
    index = int(np.argmin(errors))
    return variants[index].reshape(-1, 2), index


def extract_observations(dataset, guidance=None):
    """Keep image pixels remote; export corners, feedback poses and provenance."""
    dataset = Path(dataset).resolve()
    samples = [
        json.loads(line)
        for line in (dataset / "samples.jsonl").read_text().splitlines()
    ]
    detections = [
        json.loads(line)
        for line in (dataset / "coverage/detections.jsonl").read_text().splitlines()
    ]
    by_image = {(d["id"], d["camera_id"]): d for d in detections}
    source = json.loads((dataset / "source_simulation_trajectory.json").read_text())
    nominal = {c["id"]: c for c in source["captures"]}
    rows = []
    for sample in samples:
        for eye in EYES:
            camera = "head_forward_" + eye
            observation = sample["cameras"][camera]
            detection = by_image[(sample["id"], camera)]
            row = {
                "id": sample["id"],
                "use": sample["use"],
                "eye": eye,
                "image": observation["image"],
                "image_sha256": observation["sha256"],
                "T_body_face_r_wrist": observation["T_body_face_r_wrist"],
                "observed_q_rad": observation["observed_q_rad"],
                "desired_arm_q_rad": sample["desired_arm_q_rad"],
                "nominal_corners_px": nominal[sample["id"]]["views"][eye]["detection"][
                    "detected_corners_px"
                ],
                "detected": detection["detected"],
                "detection_method": "original_full_frame",
            }
            if detection["detected"]:
                row["corners_xy_px"] = detection["corners_xy_px"]
            elif guidance is not None:
                path = dataset / observation["image"]
                if sha(path) != observation["sha256"]:
                    raise ValueError(f"Image changed: {path}")
                expected = predict_observation(row, guidance)
                lower = np.maximum(0, np.floor(expected.min(0) - 55)).astype(int)
                upper = np.minimum(
                    [WIDTH, HEIGHT], np.ceil(expected.max(0) + 56)
                ).astype(int)
                if np.all(upper - lower > 20):
                    gray = cv2.imread(str(path), cv2.IMREAD_GRAYSCALE)
                    roi = gray[lower[1] : upper[1], lower[0] : upper[0]]
                    for method, patch in [
                        ("native_roi", roi),
                        ("native_roi_clahe", cv2.createCLAHE(2.0, (8, 8)).apply(roi)),
                    ]:
                        found, corners = cv2.findChessboardCornersSB(
                            patch,
                            (11, 8),
                            flags=(
                                cv2.CALIB_CB_NORMALIZE_IMAGE
                                | cv2.CALIB_CB_ACCURACY
                                | cv2.CALIB_CB_EXHAUSTIVE
                            ),
                        )
                        if not found:
                            continue
                        points, _ = order_corners(
                            corners.reshape(-1, 2) + lower, expected
                        )
                        errors = np.linalg.norm(points - expected, axis=1)
                        if np.sqrt(np.mean(errors**2)) <= 12 and errors.max() <= 25:
                            row.update(
                                detected=True,
                                originally_detected=False,
                                detection_method=method,
                                corners_xy_px=points.tolist(),
                            )
                            break
            rows.append(row)
    return {
        "source_dataset": str(dataset),
        "source_files_sha256": {
            name: sha(dataset / name)
            for name in (
                "samples.jsonl",
                "coverage/detections.jsonl",
                "dataset_manifest.json",
                "source_simulation_trajectory.json",
            )
        },
        "observations": rows,
    }


def fit_alignment(evidence):
    rows = sorted(
        [r for r in evidence["observations"] if r["detected"]], key=lambda r: r["eye"]
    )
    _, _, data = build_scene()
    body = data.body("body_face")
    Rbody = body.xmat.reshape(3, 3)
    nominal = []
    for eye in EYES:
        p, R = camera_pose(data, eye)
        nominal.append((Rbody.T @ R, Rbody.T @ (p - body.xpos)))
    _, board_t, board_R = board_mount("right")
    projection = FisheyeProjection()
    focal = np.array([WIDTH, HEIGHT]) / 2 / projection.scale
    ordered = {
        (r["id"], r["eye"]): order_corners(
            r["corners_xy_px"], np.asarray(r["nominal_corners_px"])
        )
        for r in rows
    }
    train = [r for r in rows if r["use"] == "fit"]
    for eye in EYES:
        if (
            sum(r["eye"] == eye for r in train) < 31
            or sum(r["eye"] == eye and r["use"] == "validation" for r in rows) < 6
        ):
            raise ValueError(
                "Alignment needs >=31 fitting and >=6 holdout views per camera"
            )

    def decode(x):
        Rb = Rotation.from_rotvec(x[:3]).as_matrix() @ board_R
        tb = board_t + x[3:6]
        cameras = []
        for i, (R0, t0) in enumerate(nominal):
            v = x[6 + i * 12 : 6 + (i + 1) * 12]
            R = R0 @ Rotation.from_rotvec(v[:3]).as_matrix()
            t = t0 + v[3:6]
            K = np.array(
                [
                    [focal[0] * np.exp(v[6]), 0, (WIDTH - 1) / 2 + v[8] * WIDTH],
                    [0, focal[1] * np.exp(v[7]), (HEIGHT - 1) / 2 + v[9] * HEIGHT],
                    [0, 0, 1],
                ]
            )
            cameras.append((R, t, K, v[10:12]))
        return Rb, tb, cameras

    def predict(x, selected):
        Rb, tb, cameras = decode(x)
        points = CORNER_LOCAL @ Rb.T + tb
        output = []
        for eye, (R, t, K, D) in zip(EYES, cameras):
            group = [r for r in selected if r["eye"] == eye]
            if not group:
                continue
            wrists = np.array([r["T_body_face_r_wrist"] for r in group])
            body_points = (
                np.einsum("nij,kj->nki", wrists[:, :3, :3], points)
                + wrists[:, None, :3, 3]
            )
            output.extend(project_optical((body_points - t) @ R, K, D))
        return np.asarray(output)

    x0 = np.zeros(30)
    x0[[16, 28]] = projection.k
    lower = np.r_[
        np.full(3, -0.4),
        np.full(3, -0.08),
        np.tile(
            np.r_[
                np.full(3, -0.35),
                np.full(3, -0.10),
                [-0.5, -0.5, -0.15, -0.15, -0.6, -0.6],
            ],
            2,
        ),
    ]
    observations = np.asarray([ordered[(r["id"], r["eye"])][0] for r in train])
    result = least_squares(
        lambda x: (predict(x, train) - observations).ravel(),
        x0,
        bounds=(lower, -lower),
        loss="soft_l1",
        f_scale=2,
        x_scale="jac",
        max_nfev=350,
        ftol=1e-10,
        xtol=1e-10,
        gtol=1e-7,
    )
    if not result.success or np.any(
        np.minimum(result.x - lower, -lower - result.x) < 1e-5
    ):
        raise RuntimeError(
            "Alignment did not converge strictly inside the geometric bounds"
        )
    Rb, tb, cameras = decode(result.x)
    Tboard = np.eye(4)
    Tboard[:3, :3], Tboard[:3, 3] = Rb, tb
    profile = {
        "format": "sw1_head_real_alignment_v1",
        "final_calibration": False,
        "image_size": [WIDTH, HEIGHT],
        "reference_frame": "body_face",
        "gripper_frame": "r_wrist",
        "T_wrist_board": Tboard.tolist(),
        "cameras": {},
        "source_dataset": evidence["source_dataset"],
        "source_files_sha256": evidence["source_files_sha256"],
        "source_counts": {eye: sum(r["eye"] == eye for r in rows) for eye in EYES},
        "fit_method": "joint robust reprojection fit; measured wrist FK; shared board mount; per-eye two-coefficient fisheye; held-out poses never optimized",
        "mount_interpretation": "effective board pose, potentially including URDF/joint-zero bias; not an isolated mechanical mounting measurement",
        "planning": {
            "minimum_corner_spacing_px": 8.0,
            "maximum_incidence_deg": 55.0,
            "observed_envelope_margin_px": 24.0,
        },
        "valid_region_source": "convex envelope of successfully detected fitting corners; validation excluded",
        "optical_shell_handling": "unperforated CAD head shell omitted only from optical rays/rendering; all collision geometry retained",
    }
    statistics = {}
    errors = []
    initial_predictions, predictions = predict(x0, rows), predict(result.x, rows)
    for row, before, after in zip(rows, initial_predictions, predictions):
        observed, flip = ordered[(row["id"], row["eye"])]
        norm = np.linalg.norm(after - observed, axis=1)
        errors.append(
            {
                "id": row["id"],
                "eye": row["eye"],
                "use": row["use"],
                "corner_order_variant": flip,
                "before_rms_px": float(
                    np.sqrt(np.mean(np.sum((before - observed) ** 2, axis=1)))
                ),
                "after_rms_px": float(np.sqrt(np.mean(norm**2))),
                "after_max_px": float(norm.max()),
                "observed_corners_px": observed.tolist(),
                "predicted_corners_px": after.tolist(),
            }
        )
    for eye, (R, t, K, D) in zip(EYES, cameras):
        T = np.eye(4)
        T[:3, :3], T[:3, 3] = R, t
        points = np.concatenate(
            [np.asarray(r["corners_xy_px"]) for r in train if r["eye"] == eye]
        )
        profile["cameras"][eye] = {
            "T_body_camera": T.tolist(),
            "K": K.tolist(),
            "D": D.tolist(),
            "observed_corner_envelope_px": cv2.convexHull(points.astype(np.float32))
            .reshape(-1, 2)
            .tolist(),
        }
        statistics[eye] = {}
        for use in ("fit", "validation"):
            subset = [e for e in errors if e["eye"] == eye and e["use"] == use]
            statistics[eye][use] = {
                "count": len(subset),
                "before_rms_px": float(
                    np.sqrt(np.mean([e["before_rms_px"] ** 2 for e in subset]))
                ),
                "after_rms_px": float(
                    np.sqrt(np.mean([e["after_rms_px"] ** 2 for e in subset]))
                ),
                "per_view_p95_rms_px": float(
                    np.percentile([e["after_rms_px"] for e in subset], 95)
                ),
            }
        if statistics[eye]["validation"]["after_rms_px"] > 8:
            raise RuntimeError(
                "Held-out prediction is too inaccurate for the 24 pixel planning margin"
            )
    profile["validation"] = statistics
    return profile, {
        "statistics": statistics,
        "observations": errors,
        "optimizer_evaluations": result.nfev,
        "profile_metadata": profile_metadata(profile),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--dataset", type=Path)
    source.add_argument("--observations", type=Path)
    parser.add_argument(
        "--recover-using",
        type=Path,
        help="Use a previous fit to guide native-pixel ROI redetection",
    )
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    guidance = (
        json.loads(args.recover_using.read_text()) if args.recover_using else None
    )
    if guidance and not args.dataset:
        parser.error("ROI recovery requires original images via --dataset")
    evidence = (
        extract_observations(args.dataset, guidance)
        if args.dataset
        else json.loads(args.observations.read_text())
    )
    profile, report = fit_alignment(evidence)
    args.output.mkdir(parents=True, exist_ok=False)
    write_json(args.output / "observations.json", evidence)
    write_json(args.output / "profile.json", profile)
    write_json(args.output / "fit_report.json", report)
    print(json.dumps(report["statistics"], indent=2))


if __name__ == "__main__":
    main()
