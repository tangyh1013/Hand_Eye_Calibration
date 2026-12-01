"""Fixed-board station check from both chassis cameras, independent of IMU drift."""
import cv2
import numpy as np


from eno_localization.sources.planar_board import (
    PlanarBoardPoseRejected as VisualStationError,
    estimate_pose as board_pose,
)


class VisualStation:
    def __init__(self, names, K):
        self.names = tuple(names)
        self.K = np.asarray(K, dtype=float)
        self.anchors = None

    def check(self, record):
        current = {name: board_pose(record['cameras'][name], self.K) for name in self.names}
        diagnostics = {}
        for name, pose in current.items():
            anchor = pose if self.anchors is None else self.anchors[name]
            # Compare the board pose parameters constrained by the solver.
            # Do not conjugate rotation uncertainty through the ~2 m board lever arm.
            translation = float(np.linalg.norm(pose[:3, 3] - anchor[:3, 3]))
            angle = float(np.linalg.norm(cv2.Rodrigues(anchor[:3, :3].T @ pose[:3, :3])[0]))
            diagnostics[name] = dict(translation_m=translation, rotation_rad=angle)
            if translation > .002 or angle > .002:
                raise VisualStationError('固定站位视觉漂移超过2mm/0.002rad: ' + name + ' ' + str(diagnostics[name]))
        if self.anchors is None:
            self.anchors = current
        return diagnostics
