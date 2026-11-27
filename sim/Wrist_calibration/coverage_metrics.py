"""Coverage of saved captures, measured independently for each full camera image."""

import hashlib
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[2] / "output/sim/Wrist_calibration"
SHAPE = (480, 640)
TARGET = 0.85


def read_board_mask(capture):
    path = ROOT / capture["board_mask_path"]
    if hashlib.sha256(path.read_bytes()).hexdigest() != capture["board_mask_sha256"]:
        raise ValueError(f"Board mask changed: {path}")
    mask = cv2.imread(str(path), cv2.IMREAD_GRAYSCALE)
    expected_shape = tuple(reversed(capture.get("image_size", [640, 480])))
    if mask is None or mask.shape != expected_shape or not np.isin(mask, [0, 255]).all():
        raise ValueError(f"Invalid board mask: {path}")
    return mask > 0


def coverage_history(plan, side, fit_only=True):
    """Union only actual saved capture masks, never movement frames or both eyes."""
    shape = tuple(reversed(plan.get("camera_assumptions", {}).get("resolution", [640, 480])))
    union = np.zeros(shape, dtype=bool)
    counts = np.zeros(shape, dtype=np.uint16)
    history = []
    for segment in plan["segments"]:
        capture = segment["capture"]
        if segment["side"] != side or not capture:
            continue
        if fit_only and capture["use"] != "fit":
            continue
        mask = read_board_mask(capture)
        union |= mask
        counts += mask
        history.append(
            {
                "id": capture["id"],
                "time_s": capture["time_s"],
                "covered_pixels": int(union.sum()),
                "fraction": float(union.mean()),
            }
        )
    return union, counts, history


def coverage_report(plan):
    report = {
        "definition": "per-camera pixel union of visible board masks across saved captures",
        "denominator_pixels": SHAPE[0] * SHAPE[1],
        "target_fraction": TARGET,
        "fit_only_for_acceptance": True,
        "sides": {},
    }
    for side in ("left", "right"):
        union, _, history = coverage_history(plan, side)
        all_union, _, all_history = coverage_history(plan, side, fit_only=False)
        report["sides"][side] = {
            "fit_capture_count": len(history),
            "all_capture_count": len(all_history),
            "fit_covered_pixels": int(union.sum()),
            "fit_union_fraction": float(union.mean()),
            "all_union_fraction": float(all_union.mean()),
            "target_met": bool(union.mean() >= TARGET),
            "history": history,
        }
    return report
