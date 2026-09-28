"""Illustrate eye-in-hand sampling in MuJoCo; never send hardware commands.

Camera mounting, intrinsics and board pose are explicit demo assumptions.
Only joint limits and ideal pinhole corner visibility are checked, not collisions.
"""

from __future__ import annotations

import argparse
import json
import logging
import threading
import time
from dataclasses import dataclass
from pathlib import Path

import mujoco
import numpy as np
from scipy.optimize import least_squares
from scipy.spatial.transform import Rotation
from view_urdf_mujoco import DEFAULT_URDF, load_spec

LOGGER = logging.getLogger(__name__)
BOARD_CENTER = np.array([1.8, 0.0, 0.84])
BOARD_CORNERS = BOARD_CENTER + np.array(
    [[0, -0.4, -0.3], [0, 0.4, -0.3], [0, 0.4, 0.3], [0, -0.4, 0.3]]
)
HFOV_DEG = 70.0
WIDTH, HEIGHT = 640, 480
# User-specified inward mounts, with an assumed 60 mm offset for visualization.
# At the URDF zero pose link7 +Y points left; optical +Z points along link7 -Z.
MOUNT_POSITIONS = {"left": np.array([0, -0.06, 0]), "right": np.array([0, 0.06, 0])}
MOUNT_ROTATION = np.array([[0, -1, 0], [-1, 0, 0], [0, 0, -1]])


@dataclass
class Sample:
    """A simulated joint configuration and its actual virtual-camera placement."""

    side: str
    label: str
    qpos: np.ndarray
    camera_position: np.ndarray
    camera_rotation: np.ndarray


def minimum_distance(hfov_deg: float, occupancy: float = 0.8) -> float:
    """Fit an aligned 0.8 × 0.6 m board in a 4:3 image, centered and undistorted."""
    if not 0 < hfov_deg < 180 or not 0 < occupancy <= 1:
        raise ValueError("FOV must be in (0, 180), occupancy in (0, 1]")
    tangent = np.tan(np.deg2rad(hfov_deg) / 2)
    return max(0.8 / (2 * tangent), 0.6 / (2 * tangent * HEIGHT / WIDTH)) / occupancy


def project_board(
    position: np.ndarray,
    rotation: np.ndarray,
    corners: np.ndarray = BOARD_CORNERS,
    hfov_deg: float = HFOV_DEG,
) -> np.ndarray:
    """Project world corners with optical x-right, y-down, z-forward axes."""
    camera_points = (corners - position) @ rotation
    if np.any(camera_points[:, 2] <= 0):
        raise ValueError("Board is behind the camera")
    focal = WIDTH / (2 * np.tan(np.deg2rad(hfov_deg) / 2))
    return camera_points[:, :2] / camera_points[:, 2, None] * focal + [WIDTH / 2, HEIGHT / 2]


def look_at_board(position: np.ndarray) -> np.ndarray:
    """Return an upright optical frame aimed at the board center."""
    forward = BOARD_CENTER - position
    forward /= np.linalg.norm(forward)
    right = np.cross(forward, [0, 0, 1])
    right /= np.linalg.norm(right)
    return np.column_stack((right, np.cross(forward, right), forward))


def build_scene() -> mujoco.MjModel:
    """Remove hands in the preview copy and add board and virtual wrist cameras."""
    spec = load_spec(DEFAULT_URDF)
    for name in ("palm_link", "r_palm_link"):
        spec.delete(spec.body(name))
    board = spec.worldbody.add_body(name="demo_board", pos=BOARD_CENTER)
    board.add_geom(
        type=mujoco.mjtGeom.mjGEOM_BOX,
        size=[0.008, 0.4, 0.3],
        rgba=[0.85, 0.85, 0.85, 1],
        contype=0,
        conaffinity=0,
    )
    # 8 × 6 squares illustrate only board size; actual inner-corner count is unknown.
    for row in range(6):
        for col in range(8):
            shade = 0.04 if (row + col) % 2 == 0 else 0.95
            board.add_geom(
                type=mujoco.mjtGeom.mjGEOM_BOX,
                pos=[-0.009, -0.35 + col * 0.1, -0.25 + row * 0.1],
                size=[0.001, 0.05, 0.05],
                rgba=[shade, shade, shade, 1],
                contype=0,
                conaffinity=0,
            )
    board.add_geom(
        type=mujoco.mjtGeom.mjGEOM_CAPSULE,
        fromto=[0.04, 0, -0.3, 0.04, 0, -0.84],
        size=[0.015, 0, 0],
        rgba=[0.3, 0.3, 0.3, 1],
        contype=0,
        conaffinity=0,
    )
    quat_wxyz = np.empty(4)
    mujoco.mju_mat2Quat(quat_wxyz, MOUNT_ROTATION.astype(float).flatten())
    vfov = np.rad2deg(2 * np.arctan(np.tan(np.deg2rad(HFOV_DEG) / 2) * HEIGHT / WIDTH))
    for side, color in (("left", [0.1, 0.65, 0.95, 1]), ("right", [0.95, 0.5, 0.12, 1])):
        body = spec.body(f"arm_{side}_link7").add_body(
            name=f"demo_{side}_optical", pos=MOUNT_POSITIONS[side], quat=quat_wxyz
        )
        body.add_geom(
            type=mujoco.mjtGeom.mjGEOM_BOX,
            pos=[0, 0, -0.025],
            size=[0.024, 0.018, 0.025],
            rgba=color,
            contype=0,
            conaffinity=0,
        )
        body.add_camera(name=f"demo_{side}_rgb", quat=[0, 1, 0, 0], fovy=vfov)
    model = spec.compile()
    model.opt.gravity[:] = 0
    model.vis.global_.offwidth = 1280
    model.vis.global_.offheight = 960
    return model


def targets(side: str) -> list[tuple[str, np.ndarray, np.ndarray]]:
    """25 stops: spatial coverage, depth changes and multi-axis orientations."""
    sign = 1 if side == "left" else -1
    center = np.array([0.55, sign * 0.27, 0.84])
    entries = [("center", [0, 0, 0], [0, 0, 0])]
    for y, z in [
        (-0.10, 0),
        (-0.10, 0.08),
        (0, 0.08),
        (0.10, 0.08),
        (0.10, 0),
        (0.10, -0.08),
        (0, -0.08),
        (-0.10, -0.08),
    ]:
        entries.append(("position", [0, y, z], [0, 0, 0]))
    entries.extend([("near", [0.08, 0, 0], [0, 0, 0]), ("far", [-0.06, 0, 0], [0, 0, 0])])
    for angles in ([7, 0, 0], [-7, 0, 0], [0, 10, 0], [0, -10, 0]):
        entries.append(("tilt", [0, 0, 0], angles))
    for roll in (-20, -10, 10, 20):
        entries.append(("roll", [0, 0, 0], [0, 0, roll]))
    for y, z, roll in [
        (-0.07, 0.06, -15),
        (0.07, 0.06, 15),
        (0.07, -0.06, -15),
        (-0.07, -0.06, 15),
    ]:
        entries.append(("combined", [-0.04, y, z], [0, 0, roll]))
    entries.extend(
        [("combined", [-0.06, 0, 0.03], [5, 5, 10]), ("combined", [-0.06, 0, -0.03], [-5, -5, -10])]
    )
    return [
        (
            label,
            center + offset,
            look_at_board(center + offset)
            @ Rotation.from_euler("xyz", angles, degrees=True).as_matrix(),
        )
        for label, offset, angles in entries
    ]


def camera_pose(data: mujoco.MjData, side: str) -> tuple[np.ndarray, np.ndarray]:
    """Read the hypothetical optical frame after forward kinematics."""
    body = data.body(f"demo_{side}_optical")
    return body.xpos.copy(), body.xmat.reshape(3, 3).copy()


def solve_arm(
    model: mujoco.MjModel,
    data: mujoco.MjData,
    side: str,
    position: np.ndarray,
    rotation: np.ndarray,
) -> None:
    """Solve a bounded 7-DOF pose problem and reject infeasible demo targets."""
    ids = [model.joint(f"arm_{side}_link{i}_joint").id for i in range(1, 8)]
    addresses = model.jnt_qposadr[ids]
    seed = data.qpos[addresses].copy()

    def residual(q: np.ndarray) -> np.ndarray:
        data.qpos[addresses] = q
        mujoco.mj_forward(model, data)
        actual_position, actual_rotation = camera_pose(data, side)
        return np.concatenate(
            (
                10 * (actual_position - position),
                Rotation.from_matrix(rotation.T @ actual_rotation).as_rotvec(),
            )
        )

    result = least_squares(
        residual,
        seed,
        bounds=(model.jnt_range[ids, 0] + 0.02, model.jnt_range[ids, 1] - 0.02),
        max_nfev=250,
        ftol=1e-10,
        xtol=1e-10,
        gtol=1e-10,
    )
    error = residual(result.x)
    if np.linalg.norm(error[:3]) > 0.002 or np.linalg.norm(error[3:]) > 0.002:
        raise ValueError(f"Unreachable {side} camera target {position}: residual {error}")


def make_plan(model: mujoco.MjModel) -> tuple[np.ndarray, list[Sample]]:
    """Hold the waist fixed, solve each arm independently and alternate arms."""
    data = mujoco.MjData(model)
    for name, angle in zip(
        ("body_link1_joint", "body_link2_joint", "body_link3_joint", "body_face_joint"),
        (0.6, -0.6, 0.1, 0),
        strict=True,
    ):
        data.qpos[model.joint(name).qposadr[0]] = angle
    for side, sign in (("left", 1), ("right", -1)):
        for i, angle in enumerate([-0.3, sign * 0.3, 0, 0.45, 0, 0, 0], 1):
            data.qpos[model.joint(f"arm_{side}_link{i}_joint").qposadr[0]] = angle
        _, position, rotation = targets(side)[0]
        solve_arm(model, data, side, position, rotation)
    home = data.qpos.copy()
    samples = []
    for side in ("left", "right"):
        data.qpos[:] = home
        for label, position, rotation in targets(side):
            solve_arm(model, data, side, position, rotation)
            actual_position, actual_rotation = camera_pose(data, side)
            pixels = project_board(actual_position, actual_rotation)
            if np.any(pixels < [32, 24]) or np.any(pixels > [608, 456]):
                raise ValueError(f"Board exceeds 5% image margin: {side} {label}: {pixels}")
            samples.append(Sample(side, label, data.qpos.copy(), actual_position, actual_rotation))
    return home, samples


def overview_camera() -> mujoco.MjvCamera:
    camera = mujoco.MjvCamera()
    mujoco.mjv_defaultCamera(camera)
    camera.lookat[:] = [0.85, 0, 0.7]
    camera.distance, camera.azimuth, camera.elevation = 3.3, 75, -22
    return camera


def trajectory(
    home: np.ndarray, samples: list[Sample], elapsed: float
) -> tuple[np.ndarray, int, bool]:
    """Move for 1.2 s, hold for 0.8 s; illustrative playback timing only."""
    if elapsed >= len(samples) * 2:
        return samples[-1].qpos.copy(), len(samples) - 1, True
    index = min(int(elapsed / 2), len(samples) - 1)
    fraction = min((elapsed % 2) / 1.2, 1)
    blend = fraction**3 * (10 + fraction * (-15 + 6 * fraction))
    previous = home if index == 0 else samples[index - 1].qpos
    return previous + blend * (samples[index].qpos - previous), index, fraction == 1


def write_report(home: np.ndarray, samples: list[Sample], path: Path) -> None:
    """Save explicit assumptions and simulated poses, not a hardware trajectory."""
    report = {
        "simulation_only": True,
        "hands_removed": True,
        "collision_checked": False,
        "hfov_deg": HFOV_DEG,
        "image_size": [WIDTH, HEIGHT],
        "board_size_m": [0.8, 0.6],
        "board_center_world_m": BOARD_CENTER.tolist(),
        "mount_translation_link7_m": {
            side: position.tolist() for side, position in MOUNT_POSITIONS.items()
        },
        "mount_rotation_link7_optical": MOUNT_ROTATION.tolist(),
        "home_qpos": home.tolist(),
        "samples": [],
    }
    for sample in samples:
        pixels = project_board(sample.camera_position, sample.camera_rotation)
        report["samples"].append(
            {
                "side": sample.side,
                "label": sample.label,
                "qpos": sample.qpos.tolist(),
                "camera_position_world_m": sample.camera_position.tolist(),
                "camera_rotation_world_optical": sample.camera_rotation.tolist(),
                "distance_to_board_center_m": float(
                    np.linalg.norm(BOARD_CENTER - sample.camera_position)
                ),
                "board_corners_px": pixels.tolist(),
            }
        )
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(report, indent=2) + "\n")


def draw_guides(
    scene: mujoco.MjvScene, samples: list[Sample], data: mujoco.MjData, side: str
) -> None:
    """Draw sample locations and a short frustum using the assumed intrinsics."""
    colors = {"left": [0.1, 0.65, 0.95, 1], "right": [0.95, 0.5, 0.12, 1]}

    def line(
        start: np.ndarray, end: np.ndarray, color: list[float], radius: float = 0.0015
    ) -> None:
        geom = scene.geoms[scene.ngeom]
        mujoco.mjv_initGeom(
            geom,
            mujoco.mjtGeom.mjGEOM_CAPSULE,
            np.zeros(3),
            np.zeros(3),
            np.eye(3).flatten(),
            np.array(color),
        )
        mujoco.mjv_connector(geom, mujoco.mjtGeom.mjGEOM_CAPSULE, radius, start, end)
        scene.ngeom += 1

    for sample in samples:
        geom = scene.geoms[scene.ngeom]
        mujoco.mjv_initGeom(
            geom,
            mujoco.mjtGeom.mjGEOM_SPHERE,
            np.array([0.005, 0.005, 0.005]),
            sample.camera_position,
            np.eye(3).flatten(),
            np.array(colors[sample.side]),
        )
        scene.ngeom += 1
    for arm in ("left", "right"):
        positions = [sample.camera_position for sample in samples if sample.side == arm]
        for first, second in zip(positions[:-1], positions[1:], strict=True):
            line(first, second, colors[arm])
    position, rotation = camera_pose(data, side)
    depth = 0.22
    half_width = depth * np.tan(np.deg2rad(HFOV_DEG) / 2)
    half_height = half_width * HEIGHT / WIDTH
    corners = np.array(
        [
            [-half_width, -half_height, depth],
            [half_width, -half_height, depth],
            [half_width, half_height, depth],
            [-half_width, half_height, depth],
        ]
    )
    corners = corners @ rotation.T + position
    for i in range(4):
        line(position, corners[i], colors[side])
        line(corners[i], corners[(i + 1) % 4], colors[side])


def play_motion(model: mujoco.MjModel, home: np.ndarray, samples: list[Sample]) -> None:
    """Play once in a native MuJoCo window; Space pauses and R restarts."""
    import mujoco.viewer

    paused, restart = threading.Event(), threading.Event()

    def key_callback(key: int) -> None:
        if key == 32:
            paused.clear() if paused.is_set() else paused.set()
        elif key in (ord("R"), ord("r")):
            restart.set()

    data = mujoco.MjData(model)
    data.qpos[:] = home
    mujoco.mj_forward(model, data)
    with mujoco.viewer.launch_passive(model, data, key_callback=key_callback) as viewer:
        with viewer.lock():
            camera = overview_camera()
            viewer.cam.lookat[:] = camera.lookat
            viewer.cam.distance = camera.distance
            viewer.cam.azimuth = camera.azimuth
            viewer.cam.elevation = camera.elevation
        LOGGER.info("Motion viewer ready: Space pause/resume, R restart; 100 s, left then right")
        elapsed, previous, last_index = 0.0, time.monotonic(), -1
        while viewer.is_running():
            now = time.monotonic()
            if restart.is_set():
                elapsed = 0
                restart.clear()
            elif not paused.is_set():
                elapsed += now - previous
            previous = now
            qpos, index, _ = trajectory(home, samples, elapsed)
            with viewer.lock():
                data.qpos[:] = qpos
                mujoco.mj_forward(model, data)
                viewer.user_scn.ngeom = 0
                draw_guides(viewer.user_scn, samples, data, samples[index].side)
            viewer.sync()
            if index != last_index:
                LOGGER.info(
                    "%s stop %02d/25: %s", samples[index].side, index % 25 + 1, samples[index].label
                )
                last_index = index
            time.sleep(0.02)


def render_motion(
    model: mujoco.MjModel, home: np.ndarray, samples: list[Sample], output: Path
) -> None:
    """Save a 25 s accelerated overview with the active wrist's rendered image."""
    import cv2
    import imageio.v2 as imageio
    from PIL import Image, ImageDraw, ImageFont

    font = ImageFont.truetype("/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf", 18)
    small = ImageFont.truetype("/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf", 15)
    data = mujoco.MjData(model)
    output.mkdir(parents=True, exist_ok=True)
    with (
        mujoco.Renderer(model, height=600, width=800) as overview,
        mujoco.Renderer(model, height=480, width=640) as wrist,
        imageio.get_writer(
            output / "motion.mp4", fps=12, codec="libx264", quality=8, macro_block_size=1
        ) as writer,
    ):
        visibility = []
        board_id = model.body("demo_board").id
        board_geoms = np.flatnonzero(model.geom_bodyid == board_id)
        wrist.enable_segmentation_rendering()
        for sample in samples:
            data.qpos[:] = sample.qpos
            mujoco.mj_forward(model, data)
            wrist.update_scene(data, camera=f"demo_{sample.side}_rgb")
            segmentation = wrist.render()
            polygon = np.rint(project_board(sample.camera_position, sample.camera_rotation)).astype(
                np.int32
            )
            mask = np.zeros((HEIGHT, WIDTH), np.uint8)
            cv2.fillConvexPoly(mask, polygon, 1)
            mask = cv2.erode(mask, np.ones((7, 7), np.uint8)).astype(bool)
            fraction = float(np.isin(segmentation[..., 0][mask], board_geoms).mean())
            visibility.append(fraction)
            if fraction < 0.995:
                raise ValueError(
                    f"Board occluded at {sample.side} {sample.label}: visible {fraction:.1%}"
                )
        wrist.disable_segmentation_rendering()
        (output / "visibility.json").write_text(
            json.dumps(
                {
                    "min_visible_board_interior_fraction": min(visibility),
                    "checked_stops": len(visibility),
                    "hands_removed": True,
                    "collision_checked": False,
                },
                indent=2,
            )
            + "\n"
        )
        for frame in range(300):
            qpos, index, holding = trajectory(home, samples, frame / 3)
            data.qpos[:] = qpos
            mujoco.mj_forward(model, data)
            side = samples[index].side
            overview.update_scene(data, camera=overview_camera())
            draw_guides(overview.scene, samples, data, side)
            wrist.update_scene(data, camera=f"demo_{side}_rgb")
            canvas = Image.new("RGB", (1280, 720), (24, 28, 33))
            canvas.paste(Image.fromarray(overview.render()), (0, 70))
            canvas.paste(Image.fromarray(wrist.render()).resize((480, 360)), (800, 100))
            draw = ImageDraw.Draw(canvas)
            title = f"W1 hand-eye sampling | {side.upper()} {index % 25 + 1:02d}/25 | {'HOLD' if holding else 'MOVE'}"
            draw.text((24, 20), title, font=font, fill="white")
            draw.text(
                (820, 70),
                f"{side.upper()} wrist RGB | 640 x 480 | HFOV 70 deg",
                font=small,
                fill="white",
            )
            position, rotation = camera_pose(data, side)
            distance = np.linalg.norm(BOARD_CENTER - position)
            for row, text in enumerate(
                [
                    f"Lens to board center: {distance:.2f} m",
                    "Board: 800 x 600 mm, fixed",
                    "Blue: left / orange: right sample positions",
                    "1.2 s move + 0.8 s hold (4x playback)",
                    "Hands removed; assumed mount + intrinsics",
                    "Grid count is illustrative, not measured",
                ]
            ):
                draw.text((810, 490 + row * 28), text, font=small, fill="white")
            writer.append_data(np.asarray(canvas))
            if frame in (5, 80, 155, 230):
                canvas.save(output / f"frame_{frame:03d}.png")
            if frame % 75 == 0:
                LOGGER.info("Rendered %d/300 frames", frame)
    LOGGER.info("Saved %s", output / "motion.mp4")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--render", action="store_true", help="Save overview + wrist-view animation"
    )
    parser.add_argument(
        "--check", action="store_true", help="Check the planned stops without a window"
    )
    parser.add_argument("--output", type=Path, default=Path("artifacts/calibration_motion"))
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")
    model = build_scene()
    home, samples = make_plan(model)
    write_report(home, samples, args.output / "plan.json")
    LOGGER.info(
        "Planned %d stops; hypothetical camera geometry, no collision validation", len(samples)
    )
    if args.render:
        render_motion(model, home, samples, args.output)
    elif not args.check:
        play_motion(model, home, samples)


if __name__ == "__main__":
    main()
