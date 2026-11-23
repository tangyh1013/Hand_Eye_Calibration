"""Image/robot observations only; simulation optical truth is not an input."""

from dataclasses import dataclass
import hashlib
import json
from pathlib import Path

import cv2
import numpy as np


def sha256(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def rigid_transform(value):
    transform = np.asarray(value, dtype=float)
    if (
        transform.shape != (4, 4)
        or not np.isfinite(transform).all()
        or not np.allclose(transform[3], [0, 0, 0, 1], atol=1e-8)
        or not np.allclose(
            transform[:3, :3].T @ transform[:3, :3], np.eye(3), atol=1e-7
        )
        or not np.isclose(np.linalg.det(transform[:3, :3]), 1, atol=1e-7)
    ):
        raise ValueError("Expected a finite rigid T_parent_child in metres")
    return transform.copy()


def board_points(pattern, square_m):
    """Board centre origin, +X along columns, +Y along rows; coordinates in m."""
    columns, rows = pattern
    if min(columns, rows) < 3 or not np.isfinite(square_m) or square_m <= 0:
        raise ValueError("Invalid checkerboard dimensions or square size")
    x, y = np.meshgrid(np.arange(columns), np.arange(rows))
    return (
        np.c_[
            x.ravel() - (columns - 1) / 2, y.ravel() - (rows - 1) / 2, np.zeros(x.size)
        ].astype(float)
        * square_m
    )


@dataclass
class Frame:
    id: str
    side: str
    use: str
    image_path: Path
    image_sha256: str
    T_base_gripper: np.ndarray
    gripper_frame: str
    corners: np.ndarray | None = None


def load_simulation(plan_path, image_root=None):
    path = Path(plan_path).resolve()
    source = json.loads(path.read_text())
    if source.get("simulation_only") is not True:
        raise ValueError("This loader accepts simulation data only")
    pattern = tuple(source["board"]["inner_corners"])
    points = board_points(pattern, source["board"]["square_size_m"])
    image_root = Path(image_root) if image_root else path.parents[2]
    frames, seen = [], set()
    for segment in source["segments"]:
        capture = segment["capture"]
        if capture is None:
            continue
        if capture["id"] in seen or capture["use"] not in ("fit", "validation"):
            raise ValueError("Capture IDs must be unique and splits explicit")
        if segment["side"] not in ("left", "right"):
            raise ValueError("Unknown wrist side")
        seen.add(capture["id"])
        frames.append(
            Frame(
                capture["id"],
                segment["side"],
                capture["use"],
                (image_root / capture["image_path"]).resolve(),
                capture["image_sha256"],
                rigid_transform(capture["T_base_gripper_planned"]),
                capture["gripper_frame"],
            )
        )
    if not frames:
        raise ValueError("No capture frames in the simulation plan")
    return frames, pattern, points


def detect_corners(frames, pattern):
    """Re-detect actual PNG pixels; never use stored predicted/detected corners."""
    size = None
    for index, frame in enumerate(frames, 1):
        if sha256(frame.image_path) != frame.image_sha256:
            raise ValueError(f"{frame.id}: image SHA256 mismatch")
        image = cv2.imread(str(frame.image_path), cv2.IMREAD_GRAYSCALE)
        if image is None:
            raise ValueError(f"{frame.id}: unreadable image")
        current = image.shape[::-1]
        if size is not None and current != size:
            raise ValueError("Mixed image resolutions are not permitted")
        size = current
        ok, corners = cv2.findChessboardCornersSB(
            image, pattern, cv2.CALIB_CB_NORMALIZE_IMAGE
        )
        if not ok or corners is None or corners.size != 2 * int(np.prod(pattern)):
            raise ValueError(f"{frame.id}: complete checkerboard was not detected")
        frame.corners = corners.reshape(-1, 2).astype(float)
        if index % 12 == 0 or index == len(frames):
            print(f"[corners] {index}/{len(frames)}", flush=True)
    return size
