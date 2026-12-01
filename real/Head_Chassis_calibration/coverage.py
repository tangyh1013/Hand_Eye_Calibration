"""Four-panel coverage, excluding validation images; no hardware imports."""

import json
from pathlib import Path

import cv2
import numpy as np

from real.common.image_coverage import (
    generate_coverage as generate_native_coverage,
    write_png,
)
from .plan import CAMERA_IDS


def generate_coverage(output, workers=4):
    output = Path(output)
    report = generate_native_coverage(
        output, workers, camera_ids=CAMERA_IDS, search_largest=True
    )
    folder = output / "coverage"
    strip = cv2.imread(str(folder / "coverage_both.png"))
    panels = np.split(strip, 4, axis=1)
    write_png(
        folder / "coverage_four.png",
        np.vstack((np.hstack(panels[:2]), np.hstack(panels[2:]))),
    )
    records = [
        json.loads(line)
        for line in (folder / "detections.jsonl").read_text().splitlines()
    ]
    # An annotated saved frame makes accidental selection of a palm board reviewable.
    for camera in CAMERA_IDS:
        candidates = [r for r in records if r["camera_id"] == camera and r["detected"]]
        if not candidates:
            continue
        row = min(candidates, key=lambda r: r["p05_corner_spacing_px"])
        image = cv2.imread(str(output / row["image"]))
        corners = np.asarray(row["corners_xy_px"], dtype=np.float32).reshape(-1, 1, 2)
        cv2.drawChessboardCorners(image, (11, 8), corners, True)
        cv2.putText(
            image,
            f"{camera} | {row['id']} | selected largest board | review this grid",
            (20, 42),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.8,
            (30, 30, 230),
            2,
        )
        write_png(folder / f"{camera}_detection_check.png", image)
    joint_ids = {r["id"] for r in records if r["use"] == "fit"}
    report["fit_stops_detected_in_all_four"] = sum(
        all(
            any(
                r["id"] == cid and r["camera_id"] == c and r["detected"]
                for r in records
            )
            for c in CAMERA_IDS
        )
        for cid in joint_ids
    )
    report["board_selection"] = (
        "largest detected grid; inspect *_detection_check.png before offline fitting"
    )
    (folder / "coverage_report.json").write_text(json.dumps(report, indent=2) + "\n")
    return report


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("--workers", type=int, default=4)
    args = parser.parse_args()
    generate_coverage(args.output, args.workers)
