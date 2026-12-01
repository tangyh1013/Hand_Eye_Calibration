"""Reference front calibration rebuilt from the installed SDK URDF.

Kinematic visualization only. Base xy/yaw are relative to the original grounded
base_link; all four waist hinges use absolute encoder angles minus pose2.
"""

import mujoco
import numpy as np

from real.Head_Chassis_calibration.front_plan import (
    CAMERAS,
    HOME,
    POINTS,
    WORLD_BOARD,
    load_plan,
    transform_xyyaw,
)
from real.common.motion import WAIST_NAMES
from sim.common.robot_model import load_fixed_robot
from .scene import Projection, add_camera, camera_pose
from Offline_calibration.verify_intrinsics.mei import MeiCamera


def optics(plan, width=1632, height=1264):
    c = plan.nominal["detector"]
    camera = MeiCamera(
        np.array(c["K"]), np.array(c["D"]), c["xi"], (c["width"], c["height"])
    )
    return {name: Projection(camera, width, height) for name in CAMERAS}


def build(plan=None):
    plan = plan or load_plan()
    spec, original, reference = load_fixed_robot()
    spec.modelname = "SW1_front_camera_calibration_96"
    for name, home in zip(WAIST_NAMES, HOME):
        joint = original.joint(name)
        jid = joint.id
        body = spec.body(original.body(original.jnt_bodyid[jid]).name)
        if abs(reference.qpos[joint.qposadr[0]] - home) > 1e-10:
            raise ValueError("SDK pose2 changed; rebuild the reference transforms")
        body.add_joint(
            name=name,
            type=mujoco.mjtJoint.mjJNT_HINGE,
            pos=original.jnt_pos[jid],
            axis=original.jnt_axis[jid],
            limited=True,
            range=original.jnt_range[jid] - home,
        )
    for parent, child in [
        ("chassis_base", "waist_link1"),
        ("waist_link1", "waist_link2"),
        ("waist_link2", "waist_link3"),
        ("waist_link3", "body_face"),
    ]:
        spec.add_exclude(bodyname1=parent, bodyname2=child)
    for name in CAMERAS:
        T = np.asarray(plan.nominal["cameras"][name])
        add_camera(
            spec.body(plan.nominal["camera_parents"][name]), name, T[:3, 3], T[:3, :3]
        )
    for geom in spec.geoms:
        geom.group = 0
        geom.contype = geom.conaffinity = 1
        parent = geom.parent.name
        if "camera_link" in parent or parent.startswith("wrist_camera"):
            geom.group = 4
            geom.contype = geom.conaffinity = 0
        elif parent == "body_face":
            geom.group = 5
        elif parent == "chassis_base":
            geom.group = 3
    quat = np.empty(4)
    mujoco.mju_mat2Quat(quat, WORLD_BOARD[:3, :3].ravel())
    board = spec.worldbody.add_body(
        name="ground_board", pos=WORLD_BOARD[:3, 3], quat=quat
    )
    board.add_geom(
        name="board_backing",
        type=mujoco.mjtGeom.mjGEOM_BOX,
        size=[0.4, 0.3, 0.006],
        pos=[0, 0, -0.006],
        rgba=[0.94, 0.94, 0.91, 1],
        group=2,
        contype=1,
        conaffinity=1,
    )
    for row in range(9):
        for col in range(12):
            shade = 0.015 if (row + col) % 2 == 0 else 0.94
            board.add_geom(
                name=f"square_{row}_{col}",
                type=mujoco.mjtGeom.mjGEOM_BOX,
                size=[0.03, 0.03, 0.00008],
                pos=[(col - 5.5) * 0.06, (4 - row) * 0.06, 0.00008],
                rgba=[shade, shade, shade, 1],
                group=2,
                contype=0,
                conaffinity=0,
            )
    spec.worldbody.add_geom(
        name="floor",
        type=mujoco.mjtGeom.mjGEOM_PLANE,
        size=[5, 4, 0.05],
        rgba=[0.22, 0.26, 0.30, 1],
        contype=1,
        conaffinity=1,
    )
    spec.worldbody.add_light(
        pos=[0, -2, 4], dir=[0.5, 0.4, -1], diffuse=[0.65, 0.65, 0.65]
    )
    spec.visual.global_.offwidth = 2048
    spec.visual.global_.offheight = 1632
    spec.visual.map.znear = 0.001
    spec.visual.headlight.ambient[:] = [0.35] * 3
    spec.visual.headlight.diffuse[:] = [0.55] * 3
    model = spec.compile()
    data = mujoco.MjData(model)
    mujoco.mj_forward(model, data)
    assert model.nq == 4
    return spec, model, data


def set_pose(model, data, base, q):
    root = model.body("base_link")
    T = transform_xyyaw(base)
    root.pos[:] = T[:3, 3]
    mujoco.mju_mat2Quat(root.quat, T[:3, :3].ravel())
    data.qpos[:] = np.asarray(q) - HOME
    mujoco.mj_forward(model, data)


def corners(data):
    return (
        POINTS @ data.body("ground_board").xmat.reshape(3, 3).T
        + data.body("ground_board").xpos
    )


def projected(data, projections):
    return {
        n: p.project(corners(data), *camera_pose(data, n))
        for n, p in projections.items()
    }
