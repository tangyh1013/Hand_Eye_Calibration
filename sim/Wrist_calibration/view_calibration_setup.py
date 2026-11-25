"""Show the SW1 V2 pose2 and a fixed Q12-800-60 board in MuJoCo.

Use the SDK's Python environment. With no arguments, open the scene viewer and
live left/right wrist previews. S saves both camera frames; Q closes both windows.
--save-scene writes a reusable MJCF with absolute references to the SDK meshes.
--render writes an overview PNG and both wrist frames, then exits.
--trajectory replays an exported arm trajectory with the base, waist and board fixed.
--speed changes simulation playback speed. Space pauses and R restarts playback.
MUJOCO_GL=egl supports headless rendering.
The board position is an initial layout in base_link coordinates, in metres.
"""

import argparse
from importlib.util import find_spec
import json
import time
import xml.etree.ElementTree as ET
from pathlib import Path

import mujoco
import numpy as np

from wrist_camera_preview import (
    WristRenderer,
    add_wrist_cameras,
    combined_preview,
    pointing_status,
    save_frames,
)


SDK_ROOT = Path(find_spec("stark_sdk_py").origin).resolve().parents[2]
URDF = SDK_ROOT / (
    "src/stark_sdk_py/descriptor/es1_v2_wujibeta2_wristcam_urdf/urdf/"
    "scout_w1_wujihand2_wristcam_1022.urdf"
)
POSE_CONFIG = SDK_ROOT / "example/cfg/sw1_pose_sequence_demo.json"
BOARD_CENTER = np.array([1.25, 0.00, 0.95])
BOARD_SIZE = np.array([0.80, 0.60])
SQUARE_SIZE = 0.06
BOARD_COLUMNS, BOARD_ROWS = 12, 9
# Board coordinates have +X right, +Y down, +Z into the printed surface.
BOARD_ROTATION = np.array([[0.0, 0.0, 1.0], [-1.0, 0.0, 0.0], [0.0, -1.0, 0.0]])


def load_fixed_robot(movable_arms=False):
    """Fix the SDK pose2 body transforms, optionally retaining both arm chains."""
    root = ET.parse(URDF).getroot()
    compiler = ET.SubElement(ET.SubElement(root, "mujoco"), "compiler")
    compiler.attrib.update(
        discardvisual="false",
        strippath="false",
        fusestatic="false",
        balanceinertia="true",
    )
    for link in root.findall("link"):
        for collision in link.findall("collision"):
            link.remove(collision)
    for mesh in root.findall(".//mesh"):
        filename = mesh.attrib["filename"]
        if filename.startswith("package://"):
            mesh_path = URDF.parent.parent / filename.split("/", 3)[3]
        else:
            mesh_path = URDF.parent / filename
        mesh.set("filename", str(mesh_path.resolve(strict=True)))

    spec = mujoco.MjSpec.from_string(ET.tostring(root, encoding="unicode"))
    model = spec.compile()
    data = mujoco.MjData(model)
    pose = next(
        p for p in json.loads(POSE_CONFIG.read_text())["poses"] if p["name"] == "pose2"
    )
    groups = {
        "waist": ["waist_joint1", "waist_joint2", "waist_joint3", "body_face_joint"],
        "left_arm": [f"arm_j{i}_l" for i in range(1, 8)],
        "right_arm": [f"arm_j{i}_r" for i in range(1, 8)],
    }
    for group, names in groups.items():
        for name, angle in zip(names, pose[group], strict=True):
            data.qpos[model.joint(name).qposadr[0]] = angle
    mujoco.mj_forward(model, data)

    for body in spec.bodies:
        if body.name == "world":
            continue
        index = model.body(body.name).id
        parent = model.body_parentid[index]
        parent_rotation = data.xmat[parent].reshape(3, 3)
        body.pos = parent_rotation.T @ (data.xpos[index] - data.xpos[parent])
        rotation = parent_rotation.T @ data.xmat[index].reshape(3, 3)
        quat_wxyz = np.empty(4)
        mujoco.mju_mat2Quat(quat_wxyz, rotation.ravel())
        body.quat = quat_wxyz
    for joint in list(spec.joints):
        if not (movable_arms and joint.name.startswith("arm_j")):
            spec.delete(joint)
    for geom in spec.geoms:
        geom.contype = 0
        geom.conaffinity = 0
        ancestor = model.body(geom.parent.name).id
        while ancestor:
            if model.body(ancestor).name in ("l_wrist", "r_wrist"):
                geom.group = 3
                break
            ancestor = model.body_parentid[ancestor]
        if geom.parent.name.startswith("wrist_camera_"):
            geom.rgba = [0.08, 0.60, 0.65, 1]
    return spec, model, data


def build_scene(movable_arms=False, board_center=None):
    board_center = np.asarray(
        BOARD_CENTER if board_center is None else board_center, dtype=float
    )
    if (
        board_center.shape != (3,)
        or not np.isfinite(board_center).all()
        or board_center[2] <= 0.32
    ):
        raise ValueError("Board center must be a finite xyz vector above the floor")
    spec, original_model, original_data = load_fixed_robot(movable_arms)
    spec.modelname = "SW1_V2_pose2_Q12_800_60"
    add_wrist_cameras(spec)
    quat_wxyz = np.empty(4)
    mujoco.mju_mat2Quat(quat_wxyz, BOARD_ROTATION.ravel())
    board = spec.worldbody.add_body(
        name="calibration_board", pos=board_center, quat=quat_wxyz
    )
    # The 12 mm backing thickness and stand are visual layout placeholders.
    board.add_geom(
        name="board_backing",
        type=mujoco.mjtGeom.mjGEOM_BOX,
        size=[BOARD_SIZE[0] / 2, BOARD_SIZE[1] / 2, 0.006],
        pos=[0, 0, 0.006],
        rgba=[0.88, 0.88, 0.88, 1],
        group=2,
    )
    for row in range(BOARD_ROWS):
        for column in range(BOARD_COLUMNS):
            shade = 0.02 if (row + column) % 2 == 0 else 0.88
            board.add_geom(
                name=f"square_{row}_{column}",
                type=mujoco.mjtGeom.mjGEOM_BOX,
                size=[SQUARE_SIZE / 2, SQUARE_SIZE / 2, 0.0001],
                pos=[
                    (column - (BOARD_COLUMNS - 1) / 2) * SQUARE_SIZE,
                    (row - (BOARD_ROWS - 1) / 2) * SQUARE_SIZE,
                    -0.0001,
                ],
                rgba=[shade, shade, shade, 1],
                group=2,
            )
    for side, lateral in (("left", 0.30), ("right", -0.30)):
        support_height = board_center[2] - 0.08
        spec.worldbody.add_geom(
            name=f"board_support_{side}",
            type=mujoco.mjtGeom.mjGEOM_BOX,
            pos=[board_center[0] + 0.07, board_center[1] + lateral, support_height / 2],
            size=[0.02, 0.02, support_height / 2],
            rgba=[0.18, 0.23, 0.28, 1],
        )
        spec.worldbody.add_geom(
            name=f"board_foot_{side}",
            type=mujoco.mjtGeom.mjGEOM_BOX,
            pos=[board_center[0] + 0.07, board_center[1] + lateral, 0.015],
            size=[0.20, 0.04, 0.015],
            rgba=[0.18, 0.23, 0.28, 1],
        )
    spec.worldbody.add_geom(
        name="floor",
        type=mujoco.mjtGeom.mjGEOM_PLANE,
        size=[4, 3, 0.05],
        rgba=[0.20, 0.24, 0.29, 1],
    )
    spec.worldbody.add_light(
        pos=[0.7, -2.2, 3.0], dir=[0.1, 0.7, -1.0], diffuse=[0.60, 0.60, 0.60]
    )
    spec.visual.global_.offwidth = 1500
    spec.visual.global_.offheight = 1000
    spec.visual.headlight.ambient[:] = [0.30, 0.30, 0.30]
    spec.visual.headlight.diffuse[:] = [0.55, 0.55, 0.55]
    spec.visual.headlight.specular[:] = [0.15, 0.15, 0.15]
    if movable_arms:
        for geom in spec.geoms:
            if geom.type == mujoco.mjtGeom.mjGEOM_MESH or geom.parent.name in (
                "world",
                "calibration_board",
            ):
                geom.contype = geom.conaffinity = 1
    model = spec.compile()
    data = mujoco.MjData(model)
    mujoco.mj_forward(model, data)
    expected_dofs = 14 if movable_arms else 0
    assert model.nq == expected_dofs and model.nv == expected_dofs
    for index in range(1, original_model.nbody):
        body = data.body(original_model.body(index).name)
        np.testing.assert_allclose(body.xpos, original_data.xpos[index], atol=1e-10)
        np.testing.assert_allclose(body.xmat, original_data.xmat[index], atol=1e-10)
    return spec, model, data


def overview_camera(board_center=None):
    board_center = BOARD_CENTER if board_center is None else board_center
    camera = mujoco.MjvCamera()
    camera.lookat[:] = [(board_center[0] + 0.16) / 2, board_center[1] / 2, 0.67]
    camera.distance = 2.25 + 0.45 * board_center[0]
    camera.azimuth = 82
    camera.elevation = -16
    return camera


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--save-scene", type=Path)
    parser.add_argument("--render", type=Path)
    parser.add_argument("--trajectory", type=Path)
    parser.add_argument(
        "--board-center",
        nargs=3,
        type=float,
        help="Static scene board center xyz in base_link, metres",
    )
    parser.add_argument("--speed", type=float, default=1.0)
    parser.add_argument(
        "--paused", action="store_true", help="Open trajectory paused at --start-at"
    )
    parser.add_argument(
        "--start-at", type=float, default=0.0, help="Simulation time in seconds"
    )
    parser.add_argument(
        "--wrist-snapshots",
        type=Path,
        default=Path(__file__).parent / "artifacts/calibration_setup/cameras",
    )
    args = parser.parse_args()
    if not np.isfinite(args.speed) or args.speed <= 0:
        parser.error("--speed must be finite and positive")
    if not np.isfinite(args.start_at) or args.start_at < 0:
        parser.error("--start-at must be finite and nonnegative")
    if args.start_at and not args.trajectory:
        parser.error("--start-at requires --trajectory")
    if args.trajectory:
        if args.board_center is not None:
            parser.error("A trajectory supplies its own fixed board center")
        board_center = np.asarray(
            json.loads(args.trajectory.read_text())["board"]["center_base_m"]
        )
    else:
        board_center = (
            BOARD_CENTER if args.board_center is None else np.asarray(args.board_center)
        )
    spec, model, data = build_scene(
        movable_arms=bool(args.trajectory), board_center=board_center
    )
    motion = None
    status = ""
    if args.trajectory:
        from calibration_motion import CalibrationMotion

        motion = CalibrationMotion(args.trajectory, model, URDF, POSE_CONFIG)
        data.qpos[:], status = motion.sample(args.start_at)
        mujoco.mj_forward(model, data)
        print(
            f"Simulation trajectory: {len(motion.segments)} segments, {motion.duration:.1f} s, {args.speed:g}x playback"
        )
    camera = overview_camera(board_center)
    for name in ("wrist_camera_l_link", "wrist_camera_r_link"):
        position = data.body(name).xpos
        print(f"{name} origin in base_link, m: {position.round(4).tolist()}")
        print(
            f"Distance to board centre, m: {np.linalg.norm(board_center - position):.3f}"
        )
    print(f"Board centre in base_link, m: {board_center.tolist()}")
    if args.save_scene:
        args.save_scene.parent.mkdir(parents=True, exist_ok=True)
        args.save_scene.write_text(spec.to_xml())
    wrist_renderer = WristRenderer(model)
    if args.render:
        from PIL import Image

        try:
            args.render.parent.mkdir(parents=True, exist_ok=True)
            with mujoco.Renderer(model, height=1000, width=1500) as renderer:
                overview_options = mujoco.MjvOption()
                overview_options.geomgroup[3] = 1
                overview_options.sitegroup[4] = 1
                renderer.update_scene(
                    data, camera=camera, scene_option=overview_options
                )
                Image.fromarray(renderer.render()).save(args.render)
            frames = wrist_renderer.render(data)
            board_stats = {
                side: wrist_renderer.board_statistics(data, side)
                for side in ("left", "right")
            }
            if motion:
                for side, info in motion.coverage_at(args.start_at).items():
                    board_stats[side].update(info)
            save_frames(
                args.wrist_snapshots,
                frames,
                combined_preview(
                    frames,
                    status=status,
                    pointing=pointing_status(data, board_center),
                    board_stats=board_stats,
                ),
            )
        finally:
            wrist_renderer.close()
        return

    import cv2
    import mujoco.viewer as viewer_module

    title = "SW1 V2 - Left wrist + Right wrist - SIMULATION"
    try:
        with viewer_module.launch_passive(
            model, data, show_left_ui=False, show_right_ui=False
        ) as viewer:
            with viewer.lock():
                viewer.opt.geomgroup[3] = 1
                viewer.opt.sitegroup[4] = 1
                viewer.cam.lookat[:] = camera.lookat
                viewer.cam.distance = camera.distance
                viewer.cam.azimuth = camera.azimuth
                viewer.cam.elevation = camera.elevation
            cv2.namedWindow(title, cv2.WINDOW_NORMAL | cv2.WINDOW_GUI_NORMAL)
            cv2.resizeWindow(title, 1280, 610 if motion else 584)
            cv2.moveWindow(title, 30, 35)
            last_frame = time.monotonic()
            frame_number = 0
            elapsed = args.start_at
            playback_updated = time.monotonic()
            paused = args.paused
            while viewer.is_running():
                frame_started = time.monotonic()
                if motion:
                    if not paused:
                        elapsed = min(
                            motion.duration,
                            elapsed + (frame_started - playback_updated) * args.speed,
                        )
                    playback_updated = frame_started
                with viewer.lock():
                    if motion:
                        data.qpos[:], status = motion.sample(elapsed)
                    mujoco.mj_forward(model, data)
                    frames = wrist_renderer.render(data)
                    board_stats = {
                        side: wrist_renderer.board_statistics(data, side)
                        for side in ("left", "right")
                    }
                    if motion:
                        for side, info in motion.coverage_at(elapsed).items():
                            board_stats[side].update(info)
                now = time.monotonic()
                frame_number += 1
                display_status = (
                    f"{status} | {args.speed:g}x | {'PAUSED' if paused else 'PLAY'} | Space pause | R restart"
                    if motion
                    else ""
                )
                preview = combined_preview(
                    frames,
                    frame_number,
                    1 / (now - last_frame),
                    display_status,
                    pointing_status(data, board_center),
                    board_stats,
                )
                last_frame = now
                cv2.imshow(title, cv2.cvtColor(preview, cv2.COLOR_RGB2BGR))
                key = cv2.waitKey(1) & 0xFF
                if motion and key == ord(" "):
                    paused = not paused
                if motion and key == ord("r"):
                    elapsed = 0.0
                    paused = False
                if frame_number == 1 or key == ord("s"):
                    save_frames(args.wrist_snapshots, frames, preview)
                    print(
                        f"Saved both wrist views to {args.wrist_snapshots}", flush=True
                    )
                if (
                    key in (ord("q"), 27)
                    or cv2.getWindowProperty(title, cv2.WND_PROP_VISIBLE) < 1
                ):
                    break
                viewer.sync()
                time.sleep(max(0, 1 / 15 - (time.monotonic() - frame_started)))
    finally:
        wrist_renderer.close()
        cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
