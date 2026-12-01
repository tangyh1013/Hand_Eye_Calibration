"""Coverage from detected corners in real native images, generated after motion."""

from concurrent.futures import ThreadPoolExecutor
from functools import partial
import json
from pathlib import Path

import cv2
import numpy as np

from real.common.motion import digest


def detect_image(task, *, search_largest=False):
    output, sample_id, use, camera, record, image_size = task
    width, height = image_size
    path = output / record["image"]
    if digest(path) != record["sha256"]:
        raise ValueError(f"Saved image checksum mismatch: {path}")
    image = cv2.imread(str(path))
    if image is None or image.shape != (height, width, 3):
        raise ValueError(f"Invalid native image: {path}")
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    flags = cv2.CALIB_CB_NORMALIZE_IMAGE | cv2.CALIB_CB_ACCURACY
    found, corners = cv2.findChessboardCornersSB(gray, (11, 8), flags=flags)
    if not found:
        found, corners = cv2.findChessboardCornersSB(
            gray, (11, 8), flags=flags | cv2.CALIB_CB_EXHAUSTIVE
        )
    candidates = []
    if found and search_largest:
        # The joint waist scene also has two 6 mm palm boards. Mask each found
        # board and search for the others, then select the largest corner hull.
        remaining = gray.copy()
        for _ in range(3):
            if not found:
                break
            points = corners.reshape(8, 11, 2)
            if not np.isfinite(points).all():
                raise ValueError(f"Invalid detected corners: {path}")
            candidates.append(corners.copy())
            mask = np.zeros_like(gray)
            cv2.fillConvexPoly(mask, np.rint(cv2.convexHull(corners)).astype(np.int32), 255)
            pitch = max(
                np.median(np.linalg.norm(np.diff(points, axis=0), axis=2)),
                np.median(np.linalg.norm(np.diff(points, axis=1), axis=2)),
            )
            radius = max(1, int(np.ceil(2 * pitch)))
            mask = cv2.dilate(mask, np.ones((2 * radius + 1, 2 * radius + 1), dtype=np.uint8))
            remaining[mask > 0] = 255
            if len(candidates) < 3:
                found, corners = cv2.findChessboardCornersSB(
                    remaining, (11, 8), flags=flags | cv2.CALIB_CB_EXHAUSTIVE
                )
        found = bool(candidates)
        if found:
            corners = max(candidates, key=lambda c: cv2.contourArea(cv2.convexHull(c)))
    result = {
        "id": sample_id,
        "use": use,
        "camera_id": camera,
        "image": record["image"],
        "detected": bool(found),
    }
    if search_largest:
        result.update(
            board_selection="largest detected 11x8 corner hull; up to three boards searched",
            detected_board_candidates=len(candidates),
        )
    if found:
        points = corners.reshape(8, 11, 2)
        if (
            not np.isfinite(points).all()
            or np.any(points < 0)
            or np.any(points >= [width, height])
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


def accumulate_coverage(records, camera_ids, image_size):
    """Only fit observations contribute; holdout views remain independent."""
    width, height = image_size
    counts = {
        camera: np.zeros((height, width), dtype=np.uint16) for camera in camera_ids
    }
    for record in records:
        if record["use"] != "fit" or not record["detected"]:
            continue
        points = np.asarray(record["corners_xy_px"], dtype=np.float32)
        hull = cv2.convexHull(points).reshape(-1, 2)
        mask = np.zeros((height, width), dtype=np.uint8)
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


def generate_coverage(
    output, workers=4, *, camera_ids, image_size=(1632, 1264),
    paired=True, search_largest=False,
):
    width, height = image_size
    if workers < 1 or not camera_ids:
        raise ValueError("Positive worker count and at least one camera are required")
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
        actual = set(sample["cameras"])
        if not actual or not actual <= set(camera_ids) or (paired and actual != set(camera_ids)):
            raise ValueError(f"Unexpected cameras in sample {sample['id']}: {actual}")
        for camera in camera_ids:
            if camera in actual:
                tasks.append((output, sample["id"], sample["use"], camera, sample["cameras"][camera], image_size))
    cv2.setNumThreads(2)
    detections = []
    with ThreadPoolExecutor(max_workers=workers) as pool:
        detector = (
            partial(detect_image, search_largest=True) if search_largest else detect_image
        )
        for result in pool.map(detector, tasks):
            detections.append(result)
            if len(detections) % 20 == 0 or len(detections) == len(tasks):
                print(
                    f"[coverage] checked {len(detections)}/{len(tasks)} images",
                    flush=True,
                )
    counts = accumulate_coverage(detections, camera_ids, image_size)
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
        "width": width,
        "height": height,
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
    for camera in camera_ids:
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
        panel = np.full((height + 110, width, 3), 245, dtype=np.uint8)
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
        sum(np.count_nonzero(c) for c in counts.values()) / (len(camera_ids) * width * height) * 100
    )
    write_png(folder / "coverage_both.png", np.concatenate(panels, axis=1))
    (folder / "coverage_report.json").write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
    print(f"[coverage] saved {folder / 'coverage_both.png'}", flush=True)
    return report

