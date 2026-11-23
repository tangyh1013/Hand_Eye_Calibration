"""Nominal wide-angle views of the two simulated wrist cameras.

The lens-tip position is estimated from the SDK camera mesh. Sensor orientation
and the radial projection are assumptions pending camera calibration. Cubemap
renders support the supplied diagonal FOV above 180 degrees.
"""

import cv2
import mujoco
import numpy as np
from functools import lru_cache
from scipy.optimize import brentq

from camera_geometry import FOV_HVD_DEG, LENS_POSITION, OPTICAL_TO_HOUSING, view_metrics


WIDTH, HEIGHT = 640, 480
FACE_SIZE = 400
SIDES = {"left": "l", "right": "r"}
FACE_DIRECTIONS = {
    "front": [0, 0, 1],
    "right": [1, 0, 0],
    "left": [-1, 0, 0],
    "down": [0, 1, 0],
    "up": [0, -1, 0],
    "back": [0, 0, -1],
}


def face_rotation(direction):
    """MuJoCo camera axes expressed in the nominal optical coordinate system."""
    forward = np.asarray(direction, dtype=float)
    up = np.array([0, 0, 1] if abs(forward[1]) > 0.5 else [0, -1, 0])
    right = np.cross(forward, up)
    up = np.cross(right, forward)
    return np.column_stack((right, up, -forward))


def add_wrist_cameras(spec):
    for side, suffix in SIDES.items():
        housing = spec.body(f"wrist_camera_{suffix}_link")
        origin = np.array(LENS_POSITION[side])
        # Display the same fixed optical axis used by the renderer. No board look-at.
        for axis, color, length in (
            (0, [1, 0.2, 0.2, 1], 0.10),
            (1, [0.2, 1, 0.2, 1], 0.10),
            (2, [0.15, 0.55, 1, 1], 0.65),
        ):
            end = origin + OPTICAL_TO_HOUSING[:, axis] * length
            housing.add_site(
                name=f"{side}_optical_axis_{axis}",
                type=mujoco.mjtGeom.mjGEOM_CAPSULE,
                fromto=np.r_[origin, end],
                size=[0.003, 0, 0],
                rgba=color,
                group=4,
            )
        housing.add_site(
            name=f"{side}_optical_forward_tip",
            type=mujoco.mjtGeom.mjGEOM_SPHERE,
            pos=end,
            size=[0.009, 0, 0],
            rgba=[0.15, 0.55, 1, 1],
            group=4,
        )
        for face, direction in FACE_DIRECTIONS.items():
            rotation = OPTICAL_TO_HOUSING @ face_rotation(direction)
            quat_wxyz = np.empty(4)
            mujoco.mju_mat2Quat(quat_wxyz, rotation.ravel())
            housing.add_camera(
                name=f"{side}_wrist_{face}",
                pos=LENS_POSITION[side],
                quat=quat_wxyz,
                fovy=90,
            )


def camera_pose(data, side):
    """Read the actual rendered camera; MuJoCo looks along -Z, image up is +Y."""
    camera = data.camera(f"{side}_wrist_front")
    return camera.xpos.copy(), camera.xmat.reshape(3, 3) @ np.diag([1.0, -1.0, -1.0])


def pointing_status(data, center):
    parts = []
    for side in SIDES:
        values = view_metrics(*camera_pose(data, side), center)
        parts.append(
            f"{side.upper()} off-axis {values['board_center_off_axis_deg']:.1f} deg / elevation {values['optical_elevation_deg']:+.1f} deg"
        )
    return " | ".join(parts)


@lru_cache(maxsize=1)
def projection_parameters():
    horizontal, vertical, diagonal = np.deg2rad(FOV_HVD_DEG) / 2

    def radius(theta, k):
        return theta * (1 + k * theta**2)

    k = brentq(
        lambda k: radius(diagonal, k) ** 2
        - radius(horizontal, k) ** 2
        - radius(vertical, k) ** 2,
        0,
        1,
    )
    return k, np.array([radius(horizontal, k), radius(vertical, k)])


def project_points(points, position, rotation):
    k, scale_xy = projection_parameters()
    optical = (points - position) @ rotation
    radial = np.linalg.norm(optical[:, :2], axis=1)
    theta = np.arctan2(radial, optical[:, 2])
    scale = np.divide(
        theta * (1 + k * theta**2),
        radial,
        out=np.zeros_like(radial),
        where=radial > 1e-12,
    )
    return (optical[:, :2] * scale[:, None] / scale_xy * 0.5 + 0.5) * [
        WIDTH,
        HEIGHT,
    ] - 0.5


def nominal_rays():
    """Fit r(theta)=theta*(1+k*theta^2) to the three nominal FOV values."""
    horizontal, vertical, diagonal = np.deg2rad(FOV_HVD_DEG) / 2

    def radius(theta, coefficient):
        return theta * (1 + coefficient * theta**2)

    coefficient = brentq(
        lambda k: radius(diagonal, k) ** 2
        - radius(horizontal, k) ** 2
        - radius(vertical, k) ** 2,
        0,
        1,
    )
    x, y = np.meshgrid(
        (np.arange(WIDTH) + 0.5) / WIDTH * 2 - 1,
        (np.arange(HEIGHT) + 0.5) / HEIGHT * 2 - 1,
    )
    x *= radius(horizontal, coefficient)
    y *= radius(vertical, coefficient)
    radial = np.hypot(x, y)
    theta = radial.copy()
    for _ in range(8):
        theta -= (radius(theta, coefficient) - radial) / (
            1 + 3 * coefficient * theta**2
        )
    scale = np.divide(np.sin(theta), radial, out=np.ones_like(radial), where=radial > 0)
    return np.stack((scale * x, scale * y, np.cos(theta)), axis=-1)


class WristRenderer:
    def __init__(self, model):
        self.board_geoms = np.flatnonzero(
            model.geom_bodyid == model.body("calibration_board").id
        )
        half = model.geom("board_backing").size[:2]
        vertices = np.array(
            [
                [-half[0], -half[1], 0],
                [half[0], -half[1], 0],
                [half[0], half[1], 0],
                [-half[0], half[1], 0],
            ]
        )
        self.board_boundary = np.concatenate(
            [
                a + np.linspace(0, 1, 32, endpoint=False)[:, None] * (b - a)
                for a, b in zip(vertices, np.roll(vertices, -1, axis=0))
            ]
        )
        rays = nominal_rays()
        directions = np.array(list(FACE_DIRECTIONS.values()))
        faces = np.argmax(rays @ directions.T, axis=-1)
        self.maps = []
        for index, (face, direction) in enumerate(FACE_DIRECTIONS.items()):
            mask = faces == index
            if not mask.any():
                continue
            camera_rays = rays @ face_rotation(direction)
            depth = np.maximum(-camera_rays[..., 2], 1e-8)
            u = FACE_SIZE / 2 * camera_rays[..., 0] / depth + (FACE_SIZE - 1) / 2
            v = -FACE_SIZE / 2 * camera_rays[..., 1] / depth + (FACE_SIZE - 1) / 2
            self.maps.append((face, mask, u.astype(np.float32), v.astype(np.float32)))
        self.options = mujoco.MjvOption()
        # Group 3 contains the dexterous hands. The user specified unobstructed capture.
        self.options.geomgroup[3] = 0
        self.options.sitegroup[4] = 0
        self.renderer = mujoco.Renderer(model, width=FACE_SIZE, height=FACE_SIZE)

    def render(self, data):
        return {side: self.render_camera(data, side) for side in SIDES}

    def board_statistics(self, data, side):
        mask = self.render_board_mask(data, side)
        board = data.body("calibration_board")
        points = self.board_boundary @ board.xmat.reshape(3, 3).T + board.xpos
        position, rotation = camera_pose(data, side)
        pixels = project_points(points, position, rotation)
        full = bool(
            np.all(pixels >= [0, 0]) and np.all(pixels <= [WIDTH - 1, HEIGHT - 1])
        )
        return {"board_pixel_fraction": float(mask.mean()), "full_board_in_frame": full}

    def render_camera(self, data, side):
        image = np.empty((HEIGHT, WIDTH, 3), dtype=np.uint8)
        for face, mask, u, v in self.maps:
            self.renderer.update_scene(
                data, camera=f"{side}_wrist_{face}", scene_option=self.options
            )
            face_image = self.renderer.render()
            projected = cv2.remap(
                face_image, u, v, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE
            )
            image[mask] = projected[mask]
        return image

    def close(self):
        self.renderer.close()

    def render_board_mask(self, data, side):
        """Count actual visible board pixels, including curved edges and occlusion."""
        result = np.zeros((HEIGHT, WIDTH), dtype=np.uint8)
        self.renderer.enable_segmentation_rendering()
        try:
            for face, mask, u, v in self.maps:
                self.renderer.update_scene(
                    data, camera=f"{side}_wrist_{face}", scene_option=self.options
                )
                segmented = self.renderer.render()
                board = (
                    (segmented[..., 1] == mujoco.mjtObj.mjOBJ_GEOM)
                    & np.isin(segmented[..., 0], self.board_geoms)
                ).astype(np.uint8)
                projected = cv2.remap(
                    board, u, v, cv2.INTER_NEAREST, borderMode=cv2.BORDER_REPLICATE
                )
                result[mask] = projected[mask]
        finally:
            self.renderer.disable_segmentation_rendering()
        return result


def combined_preview(
    frames, frame_number=0, fps=0.0, status="", pointing="", board_stats=None
):
    """Add labels around the RGB frames for the live window and saved preview."""
    preview = np.full(
        (HEIGHT + (130 if status else 104), WIDTH * 2, 3), (21, 31, 42), dtype=np.uint8
    )
    for index, side in enumerate(SIDES):
        x = index * WIDTH
        preview[44 : 44 + HEIGHT, x : x + WIDTH] = frames[side]
        if board_stats is None:
            label = f"{side.upper()} WRIST | SIMULATION | 640 x 480"
        else:
            info = board_stats[side]
            framing = "FULL BOARD" if info["full_board_in_frame"] else "CLIPPED"
            if "fit_union_fraction" in info:
                label = (
                    f"{side.upper()} | SINGLE {info['board_pixel_fraction']:.1%} | "
                    f"FIT UNION {info['fit_union_fraction']:.1%}/85% ({info['fit_capture_count']}) | {framing}"
                )
            else:
                label = f"{side.upper()} | BOARD {info['board_pixel_fraction'] * 100:.1f}% | {framing} | SIM 640x480"
        cv2.putText(
            preview,
            label,
            (x + 14, 28),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.49 if board_stats and "fit_union_fraction" in board_stats[side] else 0.58,
            (226, 236, 245),
            1,
            cv2.LINE_AA,
        )
    footer = f"Fixed wrist mounting | Nominal FOV (not measured rectified output) | Hands hidden | Frame {frame_number} | {fps:.1f} fps"
    cv2.putText(
        preview,
        footer,
        (14, HEIGHT + 66),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.52,
        (193, 211, 225),
        1,
        cv2.LINE_AA,
    )
    if status:
        cv2.putText(
            preview,
            status,
            (14, HEIGHT + 94),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.52,
            (107, 221, 183),
            1,
            cv2.LINE_AA,
        )
    if pointing:
        cv2.putText(
            preview,
            pointing,
            (14, HEIGHT + (120 if status else 94)),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.49,
            (160, 202, 255),
            1,
            cv2.LINE_AA,
        )
    return preview


def save_frames(directory, frames, preview):
    from PIL import Image

    directory.mkdir(parents=True, exist_ok=True)
    for side, frame in frames.items():
        Image.fromarray(frame).save(directory / f"{side}_wrist_sim.png")
    Image.fromarray(preview).save(directory / "both_wrists_sim.png")
