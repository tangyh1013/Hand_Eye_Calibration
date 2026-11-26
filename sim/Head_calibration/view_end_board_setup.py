"""Preview the photographed Q12-100-6 palm-side holders on SW1 V2.

Hands are retained with a simplified black glove appearance; wrist cameras are
removed. The photographed holder is approximated by a grey wrist collar, two
short bracket arms and a rounded frame parallel to the palm. The waist stays at
pose2. Mount offsets are photo estimates, not measured calibration extrinsics.
"""

from pathlib import Path
import sys

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

import argparse
import json
import time

import mujoco
import numpy as np

from sim.common.robot_model import load_fixed_robot


BOARD_SIZE = np.array([0.100, 0.100])  # Square outline visible in the latest photos.
SQUARE_SIZE = 0.006
COLUMNS, ROWS = 12, 9
BOARD_THICKNESS = 0.002  # All holder dimensions below are unmeasured estimates.
PALM_OFFSET = 0.038
BOARD_CENTER_WRIST_XZ = [-0.008, -0.065]
FRAME_BORDER = 0.010
FRAME_DEPTH = 0.007
REFERENCE_PHOTOS = [
    "codex-clipboard-893a132d-4a8e-4549-8626-2df4ea070a02.jpg",
    "codex-clipboard-9c04e10b-2ed1-4d68-b4a7-4d691c322661.jpg",
]
PRODUCT_SOURCE = "https://www.dfoptic.com/in-stock-standards-product/152.html"


def add_visual(body, name, shape, size, pos, color, **kwargs):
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
        **kwargs,
    )


def rounded_ring(spec, name, outer, inner, radii, depth):
    """Closed visual mesh with a real opening, rather than a filled rectangle."""
    loops = []
    for (width, height), radius in zip((outer, inner), radii, strict=True):
        points = []
        for corner, (sx, sy) in enumerate(((1, 1), (-1, 1), (-1, -1), (1, -1))):
            angles = np.linspace(corner * np.pi / 2, (corner + 1) * np.pi / 2, 9)
            for angle in angles:
                points.append(
                    [
                        sx * (width / 2 - radius) + radius * np.cos(angle),
                        sy * (height / 2 - radius) + radius * np.sin(angle),
                    ]
                )
        loops.append(np.asarray(points))
    count = len(loops[0])
    vertices = np.vstack(
        [np.c_[loop, np.full(count, z)] for z in (0, depth) for loop in loops]
    )
    faces = []
    for i in range(count):
        j = (i + 1) % count
        for a, b, c, d in (
            (i, count + i, count + j, j),
            (2 * count + i, 2 * count + j, 3 * count + j, 3 * count + i),
            (i, j, 2 * count + j, 2 * count + i),
            (count + i, 3 * count + i, 3 * count + j, count + j),
        ):
            faces.extend(((a, b, c), (a, c, d)))
    spec.add_mesh(
        name=name,
        uservert=vertices.ravel().tolist(),
        userface=np.asarray(faces).ravel().tolist(),
    )


def add_bar(body, name, start, end, color):
    start, end = np.asarray(start), np.asarray(end)
    quat = np.empty(4)
    mujoco.mju_quatZ2Vec(quat, end - start)
    add_visual(
        body,
        name,
        mujoco.mjtGeom.mjGEOM_BOX,
        [0.005, 0.004, np.linalg.norm(end - start) / 2],
        (start + end) / 2,
        color,
        quat=quat,
    )


def board_mount(side):
    # At pose2 the palms face each other. Mirror the fixture, keeping det(R)=+1.
    sign = -1 if side == "left" else 1
    rotation = np.array([[-sign, 0, 0], [0, 0, -sign], [0, -1, 0]], dtype=float)
    position = np.array(
        [BOARD_CENTER_WRIST_XZ[0], sign * PALM_OFFSET, BOARD_CENTER_WRIST_XZ[1]]
    )
    return sign, position, rotation


def add_end_board(spec, parent, side, board_size):
    adapter = parent.add_body(name=f"{side}_board_adapter")
    cylinder, box = mujoco.mjtGeom.mjGEOM_CYLINDER, mujoco.mjtGeom.mjGEOM_BOX
    grey = [0.42, 0.44, 0.46]
    sign, position, rotation = board_mount(side)
    add_visual(
        adapter,
        f"{side}_wrist_collar",
        mujoco.mjtGeom.mjGEOM_MESH,
        [1, 1, 1],
        [-0.008, 0, 0.008],
        grey,
        meshname="holder_collar",
    )
    # Two short stepped arms connect the collar to the proximal frame edge.
    for index, offset in enumerate((-1, 1)):
        anchor = [-0.008 + offset * 0.039, sign * 0.016, 0.017]
        elbow = [-0.008 + offset * board_size[0] / 2, sign * 0.034, 0.017]
        frame = [elbow[0], elbow[1], position[2] + board_size[1] / 2]
        add_bar(adapter, f"{side}_bracket_step_{index}", anchor, elbow, grey)
        add_bar(adapter, f"{side}_bracket_arm_{index}", elbow, frame, grey)

    quat = np.empty(4)
    mujoco.mju_mat2Quat(quat, rotation.ravel())
    board = adapter.add_body(name=f"{side}_calibration_board", pos=position, quat=quat)
    width, height = board_size
    add_visual(
        board,
        f"{side}_frame",
        mujoco.mjtGeom.mjGEOM_MESH,
        [1, 1, 1],
        [0, 0, -0.002],
        grey,
        meshname="holder_frame",
    )
    add_visual(
        board,
        f"{side}_carrier",
        box,
        [width / 2, height / 2, 0.0015],
        [0, 0, BOARD_THICKNESS + 0.0015],
        grey,
    )
    add_visual(
        board,
        f"{side}_board_backing",
        box,
        [width / 2, height / 2, BOARD_THICKNESS / 2],
        [0, 0, BOARD_THICKNESS / 2],
        [0.94, 0.93, 0.89],
    )
    # Split rounded closure tabs and dark fasteners reproduce visible photo details.
    for index, x in enumerate((-width / 2 - 0.002, width / 2 + 0.002)):
        for half in (-1, 1):
            add_visual(
                board,
                f"{side}_closure_{index}_{half}",
                cylinder,
                [0.008, 0.003, 0],
                [x, half * 0.0033, 0.001],
                grey,
                quat=[np.sqrt(0.5), -np.sqrt(0.5), 0, 0],
            )
        add_visual(
            board,
            f"{side}_fastener_{index}",
            cylinder,
            [0.004, 0.0015, 0],
            [x, -height / 2 - 0.002, -0.003],
            [0.07, 0.075, 0.08],
        )
    for row in range(ROWS):
        for column in range(COLUMNS):
            color = [0.015] * 3 if (row + column) % 2 == 0 else [0.94, 0.93, 0.89]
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
                color,
            )


def build_scene(board_size=BOARD_SIZE):
    board_size = np.asarray(board_size, dtype=float)
    if (
        board_size.shape != (2,)
        or not np.isfinite(board_size).all()
        or np.any(board_size < np.array([COLUMNS, ROWS]) * SQUARE_SIZE + 0.016)
    ):
        raise ValueError("Board width/height must fit the 72 x 54 mm pattern and frame")
    spec, _, _ = load_fixed_robot(movable_arms=True)
    spec.modelname = "SW1_V2_pose2_photo_palm_board_holders"
    # MuJoCo 3.3.7 name lookup can retain stale indices after a subtree deletion.
    # Hold the original element references before editing either arm.
    bodies = {body.name: body for body in spec.bodies}
    rounded_ring(
        spec,
        "holder_frame",
        board_size + 0.012,
        board_size - 0.008,
        (0.004, 0.012),
        FRAME_DEPTH,
    )
    rounded_ring(
        spec, "holder_collar", [0.086, 0.070], [0.070, 0.054], (0.018, 0.014), 0.009
    )
    for side, suffix in (("left", "l"), ("right", "r")):
        spec.delete(bodies[f"wrist_camera_{suffix}_link"])
        add_end_board(spec, bodies[f"{suffix}_wrist"], side, board_size)
    # Retain hand geometry; black surfaces indicate the glove, without a cloth model.
    for geom in spec.geoms:
        if geom.group == 3:
            geom.group = 1
            geom.rgba = [0.045, 0.048, 0.055, 1]
    # Prune removed camera mesh assets from the exported scene as well.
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
        "wrist_camera_l_link",
        "wrist_camera_r_link",
        "calibration_board",
    ):
        assert mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, name) == -1, name
    for side in ("l", "r"):
        assert model.body(f"{side}_wrist").id > 0
        assert model.body(f"{side}_middle_finger_tip").id > 0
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
        "overview": make_camera([0.26, 0, 0.70], 2.45, 130, -16),
        "left_mount": make_camera(left, 0.34, 110, -12),
        "right_mount": make_camera(right, 0.34, 250, -12),
        "mount_side": make_camera((left + mount) / 2, 0.36, 170, -22),
    }


def scene_metadata(data, board_size):
    result = {
        "model": "SW1 V2",
        "pose": "pose2",
        "kinematic_preview_only": True,
        "revision": "photo_palm_holder_v2",
        "reference_photos": REFERENCE_PHOTOS,
        "hands": "Original SDK open-hand geometry, black glove appearance only",
        "unmeasured": [
            "mount translation and rotation",
            "holder and plate thickness",
            "fastener spacing",
            "second arm mirrored from the photographed assembly",
        ],
        "board": {
            "product": "Q12-100-6",
            "outer_size_xy_m": list(board_size),
            "outer_size_source": "CLI --board-size-mm; default 100 x 100 mm matches square photo outline and model catalog",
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
            "design": "Grey wrist collar, paired short bracket arms, rounded split frame",
            "frame_outer_size_xy_m": (np.asarray(board_size) + 0.012).tolist(),
            "frame_visible_opening_xy_m": (np.asarray(board_size) - 0.008).tolist(),
            "frame_border_m": FRAME_BORDER,
            "frame_depth_m": FRAME_DEPTH,
            "palm_side_offset_from_wrist_origin_m": PALM_OFFSET,
            "board_center_wrist_xz_m": BOARD_CENTER_WRIST_XZ,
            "bolt_pattern": "Estimated from reference photos, not measured",
            "mount_reference": "Original URDF l_wrist/r_wrist fixed frame",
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
        _, position, rotation = board_mount(side)
        wrist_transform = np.eye(4)
        wrist_transform[:3, :3], wrist_transform[:3, 3] = rotation, position
        result["arms"][side]["T_wrist_board_estimated"] = wrist_transform.tolist()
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
        default=[100, 100],
        metavar=("WIDTH", "HEIGHT"),
        help="Outer dimensions; default 100 100, matching the latest photos",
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

    print("SW1 V2 pose2: photo-based palm-side Q12-100-6 holders, hands retained.")
    print("Mount offsets estimated from photos. Close the MuJoCo window to exit.")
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
