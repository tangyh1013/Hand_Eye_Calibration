"""Native Mei images -> measured chessboard pixels on a fixed pinhole canvas."""

import cv2
import numpy as np

from Offline_calibration.verify_intrinsics.mei import MeiCamera
from .checkerboard import detect, object_points
from .planar_board import pose_candidates


class Rectifier:
    def __init__(self, nominal):
        cfg = nominal["detector"]
        self.size = (cfg["width"], cfg["height"])
        self.K = np.asarray(nominal["rectified_K"], float)
        self.output_size = tuple(cfg.get("rectified_size", self.size))
        c = MeiCamera(np.array(cfg["K"]), np.array(cfg["D"]), cfg["xi"], self.size)
        u, v = np.meshgrid(
            np.arange(self.output_size[0]), np.arange(self.output_size[1])
        )
        rays = np.stack(
            (
                (u - self.K[0, 2]) / self.K[0, 0],
                (v - self.K[1, 2]) / self.K[1, 1],
                np.ones_like(u),
            ),
            axis=-1,
        )
        uv = c.project_rays(rays)
        self.maps = (uv[:, :, 0].astype(np.float32), uv[:, :, 1].astype(np.float32))

    def image(self, bgr):
        if bgr is None or bgr.shape[:2][::-1] != self.size:
            raise ValueError("Native image dimensions differ from intrinsics")
        return cv2.remap(bgr, *self.maps, cv2.INTER_LINEAR)

    def detect(self, bgr):
        image = self.image(bgr)
        pixels, meta = detect(cv2.cvtColor(image, cv2.COLOR_BGR2GRAY))
        record = {
            "accepted": pixels is not None,
            "detection": meta,
            "object_points": object_points().tolist(),
            "pixels": pixels.tolist() if pixels is not None else [],
        }
        if pixels is not None:
            candidates = pose_candidates(record, self.K)
            record["accepted"] = bool(candidates) and candidates[0][0] <= 2.0
            record["pnp_rms_px"] = candidates[0][0] if candidates else None
            record["camera_from_board"] = (
                candidates[0][1].tolist() if candidates else None
            )
        return record, image
