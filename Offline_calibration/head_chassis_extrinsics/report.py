"""Offline fitting, holdout reprojection images and native-image coverage."""

import argparse
from datetime import datetime, timezone
import json
from pathlib import Path

import cv2
import numpy as np

from .geometry import camera_order, pose_error
from .images import Rectifier
from .solver import Problem, solve
from Offline_calibration.verify_intrinsics.mei import MeiCamera


def write(path, record):
    Path(path).write_text(json.dumps(record, indent=2, allow_nan=False) + "\n")


def save(path, bgr):
    if not cv2.imwrite(str(path), bgr):
        raise OSError(f"Cannot save {path}")


def panel(images, names, title):
    tiles = []
    for n in names:
        tile = cv2.resize(images[n], (640, 395))
        header = np.full((40, 640, 3), 32, np.uint8)
        cv2.putText(
            header,
            n,
            (10, 26),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.6,
            (240, 240, 240),
            1,
            cv2.LINE_AA,
        )
        tiles.append(np.vstack([header, tile]))
    canvas = np.vstack([np.hstack(tiles[:2]), np.hstack(tiles[2:])])
    header = np.full((42, 1280, 3), 32, np.uint8)
    cv2.putText(
        header,
        title,
        (10, 28),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.57,
        (240, 240, 240),
        1,
        cv2.LINE_AA,
    )
    return np.vstack([header, canvas])


def coverage(dataset):
    dataset = Path(dataset)
    nominal = json.loads((dataset / "nominal.json").read_text())
    data = json.loads((dataset / "observations.json").read_text())
    names = camera_order(nominal)
    cfg = nominal["detector"]
    w, h = cfg["width"], cfg["height"]
    K = np.array(nominal["rectified_K"])
    camera = MeiCamera(np.array(cfg["K"]), np.array(cfg["D"]), cfg["xi"], (w, h))
    masks = {n: np.zeros((h, w), np.uint8) for n in names}
    for frame in data["frames"]:
        for name, record in frame["cameras"].items():
            if not record["accepted"]:
                continue
            pixels = np.array(record["pixels"])
            rays = np.c_[(pixels - K[:2, 2]) / [K[0, 0], K[1, 1]], np.ones(len(pixels))]
            uv = camera.project_rays(rays)
            cv2.fillConvexPoly(
                masks[name],
                np.rint(cv2.convexHull(uv.astype(np.float32))).astype(np.int32),
                1,
            )
    result = {n: float(100 * m.mean()) for n, m in masks.items()}
    images = {
        n: np.where(
            m[:, :, None] > 0,
            np.array([74, 170, 55], np.uint8),
            np.array([55, 55, 55], np.uint8),
        )
        for n, m in masks.items()
    }
    save(
        dataset / "coverage.png",
        panel(
            images,
            names,
            "Detected inner-corner hull union | "
            + " / ".join(f"{result[n]:.2f}%" for n in names),
        ),
    )
    write(
        dataset / "coverage.json",
        dict(
            complete=data["complete"],
            meaning="union of detected inner-corner hulls / full native image area",
            percent=result,
        ),
    )
    return result


def verify(dataset, output):
    dataset, output = Path(dataset), Path(output)
    problem = Problem(dataset)
    fit = json.loads((output / "calibration.json").read_text())
    parameters = np.array(fit["parameters"])
    predicted, _ = problem.prediction(parameters, "validation")
    d = problem.data["validation"]
    frames = {r["id"]: r for r in problem.frames}
    rectifier = Rectifier(problem.nominal)
    tiles = {}
    per_view = []
    for group in d["groups"]:
        sl = slice(group["start"], group["stop"])
        error = np.linalg.norm(predicted[sl] - d["pixels"][sl], axis=1)
        per_view.append(
            dict(
                frame=group["frame"],
                camera=group["camera"],
                rms_px=float(np.sqrt(np.mean(error**2))),
                max_px=float(error.max()),
            )
        )
        name = group["camera"]
        if name in tiles:
            continue
        path = dataset / frames[group["frame"]]["cameras"][name]["image"]
        image = rectifier.image(cv2.imread(str(path)))
        for observed, estimate in zip(d["pixels"][sl], predicted[sl]):
            cv2.circle(
                image,
                tuple(np.rint(observed).astype(int)),
                4,
                (40, 220, 40),
                1,
                cv2.LINE_AA,
            )
            cv2.drawMarker(
                image,
                tuple(np.rint(estimate).astype(int)),
                (50, 70, 250),
                cv2.MARKER_CROSS,
                6,
                1,
            )
        cv2.putText(
            image,
            f"holdout {group['frame']}: RMS {np.sqrt(np.mean(error**2)):.3f} px",
            (20, 45),
            cv2.FONT_HERSHEY_SIMPLEX,
            1,
            (240, 240, 240),
            2,
        )
        tiles[name] = image
        save(output / f"validation_{name}.png", image)
    save(
        output / "validation_overlay.png",
        panel(
            tiles,
            problem.cameras,
            "HELD-OUT IMAGES | green: detected corners | red: projection from fitted mounts + measured joints",
        ),
    )
    summary = dict(
        train=fit["train"],
        validation=fit["validation"],
        jacobian_rank=fit["jacobian_rank"],
        parameter_count=fit["parameter_count"],
        active_bound_indices=fit["active_bound_indices"],
        per_view=per_view,
        intrinsics_status=problem.nominal.get("intrinsics_status", "unspecified"),
        data_kind="simulation"
        if json.loads((dataset / "observations.json").read_text()).get("synthetic")
        else "real",
        validation_method="24 held-out poses; station board poses and mounts fitted on the other 72 poses only; no per-validation-image pose refit",
    )
    summary["numerical_checks_passed"] = bool(
        fit["success"]
        and fit["validation"]["rms_px"] < 1.0
        and fit["validation"]["p95_px"] < 2.0
        and fit["jacobian_rank"] == fit["parameter_count"]
        and not fit["active_bound_indices"]
        and fit["validation"]["minimum_depth_m"] > 0
    )
    if summary["data_kind"] == "simulation":
        summary["simulated_mount_recovery"] = {
            n: pose_error(fit["camera_transforms"][n], problem.nominal["cameras"][n])
            for n in problem.cameras
        }
    write(output / "verification.json", summary)
    mounts = [
        dict(
            parent=problem.nominal["camera_parents"][n],
            child=problem.frame_contract["optical_frames"][n],
            parent_from_child=fit["camera_transforms"][n],
        )
        for n in problem.cameras
    ]
    write(
        output / "static_mounts.json",
        dict(
            transform_convention="parent_from_child",
            length_unit="m",
            optical_axes="x_right_y_down_z_forward",
            mounts=mounts,
            joint_offsets_rad=fit["joint_offsets_rad"],
            numerical_checks_passed=summary["numerical_checks_passed"],
            intrinsics_status=summary["intrinsics_status"],
            data_kind=summary["data_kind"],
        ),
    )
    coverage(dataset)
    print(
        f"[verify] {summary['data_kind']}: holdout RMS {fit['validation']['rms_px']:.4f} px; rank {fit['jacobian_rank']}/{fit['parameter_count']}; checks={summary['numerical_checks_passed']}",
        flush=True,
    )
    return summary


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--dataset", type=Path, required=True)
    p.add_argument("--output", type=Path)
    p.add_argument("--verify-only", action="store_true")
    args = p.parse_args(argv)
    root = Path(__file__).resolve().parents[2] / "output"
    dataset = args.dataset.resolve()
    output = (
        args.output
        or dataset / f"fit_{datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%S_%fZ')}"
    ).resolve()
    if not output.is_relative_to(root.resolve()):
        p.error("Write results below project output/")
    if not args.verify_only:
        solve(dataset, output)
    result = verify(dataset, output)
    if not result["numerical_checks_passed"]:
        raise SystemExit(
            "Calibration did not pass numerical validation; inspect verification.json"
        )


if __name__ == "__main__":
    main()
