"""Coverage from detected corners in real native images, generated after motion."""

from concurrent.futures import ThreadPoolExecutor
import json
from pathlib import Path

import cv2
import numpy as np

from real.Head_calibration.camera_capture import CAMERA_IDS, WIDTH, HEIGHT
from real.Head_calibration.capture_dataset import write_json
from real.common.motion import digest


def detect_image(task):
    output, sample_id, use, camera, record = task
    path = output / record["image"]
    if digest(path) != record["sha256"]:
        raise ValueError(f"Saved image checksum mismatch: {path}")
    image = cv2.imread(str(path))
    if image is None or image.shape != (HEIGHT, WIDTH, 3):
        raise ValueError(f"Invalid native image: {path}")
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    flags = cv2.CALIB_CB_NORMALIZE_IMAGE | cv2.CALIB_CB_ACCURACY
    found, corners = cv2.findChessboardCornersSB(gray, (11, 8), flags=flags)
    if not found:
        found, corners = cv2.findChessboardCornersSB(
            gray, (11, 8), flags=flags | cv2.CALIB_CB_EXHAUSTIVE
        )
    result = {
        "id": sample_id,
        "use": use,
        "camera_id": camera,
        "image": record["image"],
        "detected": bool(found),
    }
    if found:
        points = corners.reshape(8, 11, 2)
        if (
            not np.isfinite(points).all()
            or np.any(points < 0)
            or np.any(points >= [WIDTH, HEIGHT])
        ):
            raise ValueError(f"Invalid detected corners: {path}")
        spacing = np.concatenate(
            (
                np.linalg.norm(np.diff(points, axis=0), axis=2).ravel(),
                np.linalg.norm(np.diff(points, axis=1), axis=2).ravel(),
            )
        )
        result.update(
            corners_xy_px=points.reshape(-1, 2).tolist(),
            median_corner_spacing_px=float(np.median(spacing)),
            p05_corner_spacing_px=float(np.percentile(spacing, 5)),
        )
    return result


def accumulate_coverage(records):
    """Only fit observations contribute; holdout views remain independent."""
    counts = {
        camera: np.zeros((HEIGHT, WIDTH), dtype=np.uint16) for camera in CAMERA_IDS
    }
    for record in records:
        if record["use"] != "fit" or not record["detected"]:
            continue
        points = np.asarray(record["corners_xy_px"], dtype=np.float32)
        hull = cv2.convexHull(points).reshape(-1, 2)
        mask = np.zeros((HEIGHT, WIDTH), dtype=np.uint8)
        cv2.fillConvexPoly(mask, np.rint(hull).astype(np.int32), 1)
        counts[record["camera_id"]] += mask
    return counts


def color_coverage(counts):
    # BGR: background gray; 1 red; 2 orange; 3 yellow; 4+ green.
    palette = np.asarray(
        [[65, 65, 65], [55, 70, 210], [20, 140, 230], [45, 215, 235], [65, 170, 65]],
        dtype=np.uint8,
    )
    return palette[np.minimum(counts, 4)]


def write_png(path, image):
    if not cv2.imwrite(str(path), image):
        raise OSError(f"Cannot write coverage image: {path}")


def generate_coverage(output, workers=4):
    output = Path(output)
    samples = [
        json.loads(line)
        for line in (output / "samples.jsonl").read_text().splitlines()
        if line.strip()
    ]
    if len({s["id"] for s in samples}) != len(samples):
        raise ValueError("Duplicate capture IDs in dataset")
    tasks = []
    for sample in samples:
        if sample["use"] not in ("fit", "validation"):
            raise ValueError(f"Unknown image purpose: {sample['use']}")
        for camera in CAMERA_IDS:
            tasks.append(
                (output, sample["id"], sample["use"], camera, sample["cameras"][camera])
            )
    cv2.setNumThreads(2)
    detections = []
    with ThreadPoolExecutor(max_workers=workers) as pool:
        for result in pool.map(detect_image, tasks):
            detections.append(result)
            if len(detections) % 20 == 0 or len(detections) == len(tasks):
                print(
                    f"[coverage] checked {len(detections)}/{len(tasks)} images",
                    flush=True,
                )
    counts = accumulate_coverage(detections)
    folder = output / "coverage"
    folder.mkdir(exist_ok=True)
    with (folder / "detections.jsonl").open("w", encoding="utf-8") as stream:
        for result in detections:
            stream.write(json.dumps(result, allow_nan=False) + "\n")
    report = {
        "metric": "union of detected inner-corner convex hulls / all native image pixels",
        "source": "saved real images, never simulation projections",
        "fit_only": True,
        "validation_excluded_from_coverage": True,
        "board_outer_area_estimated": False,
        "width": WIDTH,
        "height": HEIGHT,
        "colors": {
            "gray": 0,
            "red": 1,
            "orange": 2,
            "yellow": 3,
            "green": "4+ fit observations",
        },
        "cameras": {},
    }
    panels = []
    for camera in CAMERA_IDS:
        rows = [d for d in detections if d["camera_id"] == camera]
        count = counts[camera]
        percent = float(np.count_nonzero(count) / count.size * 100)
        stats = {
            "saved_images": len(rows),
            "detected_images": sum(d["detected"] for d in rows),
            "fit_images": sum(d["use"] == "fit" for d in rows),
            "detected_fit_images": sum(
                d["detected"] and d["use"] == "fit" for d in rows
            ),
            "detected_validation_images": sum(
                d["detected"] and d["use"] == "validation" for d in rows
            ),
            "corner_hull_coverage_percent": percent,
            "pixels_with_4plus_fit_views_percent": float(np.mean(count >= 4) * 100),
        }
        report["cameras"][camera] = stats
        np.save(folder / f"{camera}_counts.npy", count)
        colored = color_coverage(count)
        write_png(folder / f"{camera}.png", colored)
        panel = np.full((HEIGHT + 110, WIDTH, 3), 245, dtype=np.uint8)
        panel[110:] = colored
        label = f"{camera} | corner hull {percent:.2f}% | fit {stats['detected_fit_images']}/{stats['fit_images']}"
        cv2.putText(
            panel, label, (22, 43), cv2.FONT_HERSHEY_SIMPLEX, 0.85, (30, 30, 30), 2
        )
        cv2.putText(
            panel,
            "OBSERVATIONS: gray 0 / red 1 / orange 2 / yellow 3 / green 4+; fit only",
            (22, 85),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.7,
            (30, 30, 30),
            2,
        )
        panels.append(panel)
    report["combined_pixel_coverage_percent"] = float(
        sum(np.count_nonzero(c) for c in counts.values()) / (2 * WIDTH * HEIGHT) * 100
    )
    write_png(folder / "coverage_both.png", np.concatenate(panels, axis=1))
    write_json(folder / "coverage_report.json", report)
    print(f"[coverage] saved {folder / 'coverage_both.png'}", flush=True)
    return report


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("dataset", type=Path)
    parser.add_argument("--workers", type=int, default=4)
    args = parser.parse_args()
    if args.workers < 1:
        parser.error("--workers must be positive")
    generate_coverage(args.dataset, args.workers)
