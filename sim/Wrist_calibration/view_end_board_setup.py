"""Preview Q12-100-6 targets rigidly attached to the SW1 V2 arm ends.

Both old hands, hand adapters and wrist camera housings are removed. The waist
is fixed at pose2. This is a kinematic layout preview, not a dynamics model or
a manufacturing drawing. No robot connection or trajectory playback is used.
"""

import argparse
import json
from pathlib import Path
import time

import mujoco
import numpy as np

from view_calibration_setup import load_fixed_robot


BOARD_SIZE = np.array([0.110, 0.080])  # User's physical outline; long edge horizontal.
SQUARE_SIZE = 0.006
COLUMNS, ROWS = 12, 9
BOARD_THICKNESS = 0.0016  # Unmeasured visual placeholder.
FLANGE_THICKNESS = 0.004
POST_LENGTH = 0.040
CARRIER_THICKNESS = 0.003
BOARD_OFFSET = FLANGE_THICKNESS + POST_LENGTH + CARRIER_THICKNESS + BOARD_THICKNESS
# Board +X: image right, +Y: image down, +Z: into the printed face.
BOARD_ROTATION = np.array([[0.0, -1.0, 0.0], [1.0, 0.0, 0.0], [0.0, 0.0, 1.0]])
PRODUCT_SOURCE = "https://www.dfoptic.com/in-stock-standards-product/152.html"


def add_visual(body, name, shape, size, pos, color):
    """Keep fixture visuals out of inertia estimates and collision checks."""
    return body.add_geom(
        name=name,
        type=shape,
        size=size,
        pos=pos,
        rgba=[*color, 1],
        contype=0,
        conaffinity=0,
        density=0,
        group=2,
    )


def add_end_board(parent, side, mount_pos, mount_quat, board_size):
    adapter = parent.add_body(
        name=f"{side}_board_adapter", pos=mount_pos, quat=mount_quat
    )
    cylinder, box = mujoco.mjtGeom.mjGEOM_CYLINDER, mujoco.mjtGeom.mjGEOM_BOX
    metal, carrier_color = [0.48, 0.54, 0.60], [0.07, 0.32, 0.38]
    add_visual(
        adapter,
        f"{side}_flange_disk",
        cylinder,
        [0.024, FLANGE_THICKNESS / 2, 0],
        [0, 0, -FLANGE_THICKNESS / 2],
        metal,
    )
    add_visual(
        adapter,
        f"{side}_standoff",
        cylinder,
        [0.008, POST_LENGTH / 2, 0],
        [0, 0, -FLANGE_THICKNESS - POST_LENGTH / 2],
        metal,
    )
    # Fastener positions are illustrative; the real flange hole pattern is unknown.
    for index, (x, y) in enumerate(
        ((0.013, 0.013), (-0.013, 0.013), (-0.013, -0.013), (0.013, -0.013))
    ):
        add_visual(
            adapter,
            f"{side}_flange_bolt_{index}",
            cylinder,
            [0.0028, 0.0015, 0],
            [x, y, -FLANGE_THICKNESS - 0.0015],
            [0.12, 0.14, 0.16],
        )

    quat = np.empty(4)
    mujoco.mju_mat2Quat(quat, BOARD_ROTATION.ravel())
    board = adapter.add_body(
        name=f"{side}_calibration_board", pos=[0, 0, -BOARD_OFFSET], quat=quat
    )
    width, height = board_size
    add_visual(
        board,
        f"{side}_carrier",
        box,
        [width / 2 + 0.003, height / 2 + 0.003, CARRIER_THICKNESS / 2],
        [0, 0, BOARD_THICKNESS + CARRIER_THICKNESS / 2],
        carrier_color,
    )
    add_visual(
        board,
        f"{side}_board_backing",
        box,
        [width / 2, height / 2, BOARD_THICKNESS / 2],
        [0, 0, BOARD_THICKNESS / 2],
        [0.96, 0.96, 0.95],
    )
    # Edge clips grip the white margin without obscuring any of the pattern.
    for index, (x, y) in enumerate(
        (
            (-width / 2 + 0.002, -height / 2 + 0.006),
            (-width / 2 + 0.002, height / 2 - 0.006),
            (width / 2 - 0.002, -height / 2 + 0.006),
            (width / 2 - 0.002, height / 2 - 0.006),
        )
    ):
        add_visual(
            board,
            f"{side}_edge_clip_{index}",
            box,
            [0.005, 0.004, 0.0015],
            [x, y, 0],
            carrier_color,
        )
    for row in range(ROWS):
        for column in range(COLUMNS):
            shade = 0.015 if (row + column) % 2 == 0 else 0.96
            add_visual(
                board,
                f"{side}_square_{row}_{column}",
                box,
                [SQUARE_SIZE / 2, SQUARE_SIZE / 2, 0.000025],
                [
                    (column - (COLUMNS - 1) / 2) * SQUARE_SIZE,
                    (row - (ROWS - 1) / 2) * SQUARE_SIZE,
                    -0.000025,
                ],
                [shade, shade, shade],
            )


def build_scene(board_size=BOARD_SIZE):
    board_size = np.asarray(board_size, dtype=float)
    if (
        board_size.shape != (2,)
        or not np.isfinite(board_size).all()
        or np.any(board_size < np.array([COLUMNS, ROWS]) * SQUARE_SIZE + 0.016)
    ):
        raise ValueError("Board width/height must fit the 72 x 54 mm pattern and clips")
    spec, _, _ = load_fixed_robot(movable_arms=True)
    spec.modelname = "SW1_V2_pose2_dual_Q12_100_6_end_boards"
    # MuJoCo 3.3.7 name lookup can retain stale indices after a subtree deletion.
    # Hold the original element references before editing either arm.
    bodies = {body.name: body for body in spec.bodies}
    for side, suffix in (("left", "l"), ("right", "r")):
        old_mount = bodies[f"{suffix}_mount"]
        mount_pos, mount_quat = old_mount.pos.copy(), old_mount.quat.copy()
        spec.delete(old_mount)  # Recursively removes the hand AND wrist camera.
        add_end_board(
            bodies[f"arm_link7_{suffix}"], side, mount_pos, mount_quat, board_size
        )
    # Prune removed hand/camera mesh assets from the exported scene as well.
    used_meshes = {geom.meshname for geom in spec.geoms if geom.meshname}
    for mesh in list(spec.meshes):
        if mesh.name not in used_meshes:
            spec.delete(mesh)
    spec.worldbody.add_geom(
        name="floor",
        type=mujoco.mjtGeom.mjGEOM_PLANE,
        size=[3, 3, 0.01],
        rgba=[0.24, 0.29, 0.35, 1],
        contype=0,
        conaffinity=0,
    )
    spec.add_texture(
        name="studio_sky",
        type=mujoco.mjtTexture.mjTEXTURE_SKYBOX,
        builtin=mujoco.mjtBuiltin.mjBUILTIN_GRADIENT,
        rgb1=[0.80, 0.86, 0.92],
        rgb2=[0.40, 0.48, 0.58],
        width=512,
        height=3072,
    )
    spec.worldbody.add_light(
        pos=[2, -2, 3], dir=[-0.5, 0.4, -1], diffuse=[0.65, 0.65, 0.65], castshadow=True
    )
    spec.visual.headlight.ambient[:] = [0.35, 0.35, 0.35]
    spec.visual.headlight.diffuse[:] = [0.55, 0.55, 0.55]
    spec.visual.headlight.specular[:] = [0.1, 0.1, 0.1]
    spec.visual.global_.offwidth = 1600
    spec.visual.global_.offheight = 1100
    spec.visual.quality.offsamples = 4
    spec.visual.map.znear = 0.001
    model = spec.compile()
    data = mujoco.MjData(model)
    mujoco.mj_forward(model, data)
    assert model.nq == model.nv == 14
    for name in (
        "l_mount",
        "r_mount",
        "l_wrist",
        "r_wrist",
        "wrist_camera_l_link",
        "wrist_camera_r_link",
        "calibration_board",
    ):
        assert mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, name) == -1, name
    return spec, model, data


def make_camera(lookat, distance, azimuth, elevation):
    camera = mujoco.MjvCamera()
    camera.lookat[:] = lookat
    camera.distance, camera.azimuth, camera.elevation = distance, azimuth, elevation
    return camera


def preview_cameras(data):
    left = data.body("left_calibration_board").xpos
    right = data.body("right_calibration_board").xpos
    mount = data.body("left_board_adapter").xpos
    return {
        "overview": make_camera([0.22, 0, 0.70], 2.45, 155, -14),
        "left_mount": make_camera(left, 0.30, 198, -10),
        "right_mount": make_camera(right, 0.30, 162, -10),
        "mount_side": make_camera((left + mount) / 2, 0.32, 105, -15),
    }


def scene_metadata(data, board_size):
    result = {
        "model": "SW1 V2",
        "pose": "pose2",
        "kinematic_preview_only": True,
        "board": {
            "product": "Q12-100-6",
            "outer_size_xy_m": list(board_size),
            "outer_size_source": "CLI --board-size-mm; default is user's 110 x 80 mm outline",
            "catalog_outer_size_xy_m": [0.100, 0.100],
            "pattern_source": PRODUCT_SOURCE,
            "squares_columns_rows": [COLUMNS, ROWS],
            "inner_corners_columns_rows": [COLUMNS - 1, ROWS - 1],
            "square_size_m": SQUARE_SIZE,
            "pattern_size_xy_m": [COLUMNS * SQUARE_SIZE, ROWS * SQUARE_SIZE],
            "thickness_m_unmeasured": BOARD_THICKNESS,
            "frame": "Origin: printed face center; X right, Y down, Z into board",
        },
        "fixture": {
            "design": "Flange disk, rigid standoff, backing carrier and edge clips",
            "flange_diameter_m": 0.048,
            "flange_thickness_m": FLANGE_THICKNESS,
            "standoff_length_m": POST_LENGTH,
            "standoff_diameter_m": 0.016,
            "carrier_thickness_m": CARRIER_THICKNESS,
            "flange_to_printed_face_m": BOARD_OFFSET,
            "bolt_pattern": "Illustrative only; measure real flange before fabrication",
            "mount_reference": "Original URDF l_mount/r_mount fixed joint frame",
            "mass_and_inertia": "Not calibrated; fixture geoms are visual only",
        },
        "arms": {},
    }
    for side, suffix in (("left", "l"), ("right", "r")):
        board, flange = (
            data.body(f"{side}_calibration_board"),
            data.body(f"arm_link7_{suffix}"),
        )
        rotation = flange.xmat.reshape(3, 3)
        transform = np.eye(4)
        transform[:3, :3] = rotation.T @ board.xmat.reshape(3, 3)
        transform[:3, 3] = rotation.T @ (board.xpos - flange.xpos)
        result["arms"][side] = {
            "T_arm_link7_board": transform.tolist(),
            "board_center_base_m": board.xpos.tolist(),
            "outward_normal_base": (-board.xmat.reshape(3, 3)[:, 2]).tolist(),
        }
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--render-dir",
        type=Path,
        help="Save four PNG views, scene XML and metadata, then exit",
    )
    parser.add_argument(
        "--board-size-mm",
        nargs=2,
        type=float,
        default=[110, 80],
        metavar=("WIDTH", "HEIGHT"),
        help="Outer dimensions; default 110 80",
    )
    parser.add_argument(
        "--view",
        choices=["overview", "left_mount", "right_mount", "mount_side"],
        default="overview",
        help="Initial interactive viewer camera",
    )
    args = parser.parse_args()
    board_size = np.asarray(args.board_size_mm) / 1000
    try:
        spec, model, data = build_scene(board_size)
    except ValueError as error:
        parser.error(str(error))
    cameras = preview_cameras(data)
    if args.render_dir:
        from PIL import Image

        args.render_dir.mkdir(parents=True, exist_ok=True)
        with mujoco.Renderer(model, height=1000, width=1500) as renderer:
            for name, camera in cameras.items():
                renderer.update_scene(data, camera=camera)
                Image.fromarray(renderer.render()).save(args.render_dir / f"{name}.png")
        (args.render_dir / "scene.xml").write_text(spec.to_xml(), encoding="utf-8")
        (args.render_dir / "setup.json").write_text(
            json.dumps(scene_metadata(data, board_size), indent=2) + "\n",
            encoding="utf-8",
        )
        print(f"Saved end-board preview: {args.render_dir.resolve()}")
        return

    from mujoco import viewer

    print("SW1 V2 pose2: two end-mounted Q12-100-6 targets; no hands or wrist cameras.")
    print("Kinematic preview. Close the MuJoCo window to exit.")
    with viewer.launch_passive(model, data) as window:
        selected = cameras[args.view]
        window.cam.lookat[:] = selected.lookat
        window.cam.distance = selected.distance
        window.cam.azimuth = selected.azimuth
        window.cam.elevation = selected.elevation
        while window.is_running():
            mujoco.mj_forward(model, data)
            window.sync()
            time.sleep(1 / 30)


if __name__ == "__main__":
    main()
