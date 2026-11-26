"""SDK model and fixed pose2 construction shared by calibration scenes."""

from importlib.util import find_spec
import json
from pathlib import Path
import xml.etree.ElementTree as ET

import mujoco
import numpy as np

SDK_ROOT = Path(find_spec("stark_sdk_py").origin).resolve().parents[2]


URDF = SDK_ROOT / (
    "src/stark_sdk_py/descriptor/es1_v2_wujibeta2_wristcam_urdf/urdf/"
    "scout_w1_wujihand2_wristcam_1022.urdf"
)


POSE_CONFIG = SDK_ROOT / "example/cfg/sw1_pose_sequence_demo.json"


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
