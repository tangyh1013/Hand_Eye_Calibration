"""User-specified 800x600 board, 720x540 pattern, 60mm checker squares."""

import json
from pathlib import Path
import cv2
import numpy as np

FLAGS = cv2.CALIB_CB_EXHAUSTIVE | cv2.CALIB_CB_ACCURACY

SPEC = {
    "type": "checkerboard",
    "model": "QP12-800-60",
    "board_width_m": 0.8,
    "board_height_m": 0.6,
    "pattern_width_m": 0.72,
    "pattern_height_m": 0.54,
    "square_size_m": 0.06,
    "square_columns": 12,
    "square_rows": 9,
    "inner_columns": 11,
    "inner_rows": 8,
    "assumptions": "centred plain checkerboard; top-left square black defines the board coordinate convention",
}


def object_points():
    return np.array(
        [
            [(col - 5) * 0.06, (3.5 - row) * 0.06, 0.0]
            for row in range(8)
            for col in range(11)
        ]
    )


def detect(gray):
    found, corners, meta = cv2.findChessboardCornersSBWithMeta(gray, (11, 8), FLAGS)
    if not found:
        return None, {"reason": "complete_11x8_grid_not_detected"}
    points = corners.reshape(88, 2)
    grid = np.array([[col, row] for row in range(8) for col in range(11)], np.float32)
    H, _ = cv2.findHomography(grid, points, 0)
    samples = cv2.perspectiveTransform(
        np.array([[[-0.5, -0.5], [10.5, 7.5]]], np.float32), H
    )[0]
    if any(
        not (2 < x < gray.shape[1] - 2 and 2 < y < gray.shape[0] - 2)
        for x, y in samples
    ):
        return None, {"reason": "corner_colour_sample_outside_image"}
    brightness = [
        float(cv2.getRectSubPix(gray, (3, 3), (float(x), float(y))).mean())
        for x, y in samples
    ]
    reversed_order = brightness[0] > brightness[1]
    if abs(brightness[0] - brightness[1]) < 20:
        return None, {
            "reason": "ambiguous_black_white_orientation",
            "corner_brightness": brightness,
        }
    if reversed_order:
        points = points[::-1].copy()
    return points, {
        "reason": "accepted",
        "reversed_order": reversed_order,
        "corner_brightness": brightness,
    }


def check_pixel_convention():
    image = np.full((600, 800), 255, np.uint8)
    for row in range(9):
        for col in range(12):
            if (row + col) % 2 == 0:
                image[
                    30 + row * 60 : 30 + (row + 1) * 60,
                    40 + col * 60 : 40 + (col + 1) * 60,
                ] = 0
    expected = np.array(
        [
            [100 + col * 60 - 0.5, 90 + row * 60 - 0.5]
            for row in range(8)
            for col in range(11)
        ]
    )
    checks = []
    for angle in range(4):
        if angle:
            image = cv2.rotate(image, cv2.ROTATE_90_CLOCKWISE)
            old_height = image.shape[1]
            expected = np.column_stack(
                (old_height - 1 - expected[:, 1], expected[:, 0])
            )
        points, meta = detect(image)
        if points is None:
            raise AssertionError(meta)
        error = np.linalg.norm(points - expected, axis=1)
        checks.append(
            {
                "rotation_deg": angle * 90,
                "rms_px": float(np.sqrt(np.mean(error**2))),
                "max_px": float(error.max()),
                "orientation": meta,
            }
        )
        if error.max() > 0.3:
            raise AssertionError(
                f"Corner order/pixel convention mismatch: {checks[-1]}"
            )
    return checks


if __name__ == "__main__":
    checks = check_pixel_convention()
    output = (
        Path(__file__).resolve().parents[2]
        / "output/Offline_calibration/head_chassis_extrinsics/pattern_checks.json"
    )
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(
        json.dumps({"spec": SPEC, "passed": True, "checks": checks}, indent=2)
    )
    print(json.dumps(checks, indent=2))
