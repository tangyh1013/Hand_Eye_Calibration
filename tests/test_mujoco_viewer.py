"""Check URDF import against the source model's independent FK implementation."""

import hashlib

import mujoco
import numpy as np
import pinocchio as pin
import pytest
from view_urdf_mujoco import DEFAULT_URDF, load_model


@pytest.fixture(scope="module")
def model():
    return load_model(DEFAULT_URDF)


def test_loading_preserves_source_and_fixed_frames(model):
    before = hashlib.sha256(DEFAULT_URDF.read_bytes()).digest()
    load_model(DEFAULT_URDF)
    assert hashlib.sha256(DEFAULT_URDF.read_bytes()).digest() == before
    for name in ("base_link", "body_face", "left_camera_link", "right_camera_link"):
        assert mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, name) >= 0
    assert not np.any(model.jnt_type == mujoco.mjtJoint.mjJNT_FREE)


@pytest.mark.parametrize("angle", [0.0, 0.25, -0.35])
def test_wrist_and_camera_frames_match_pinocchio(model, angle):
    reference = pin.buildModelFromUrdf(str(DEFAULT_URDF))
    reference_data = reference.createData()
    q = pin.neutral(reference)
    data = mujoco.MjData(model)
    for side in ("left", "right"):
        for index in range(1, 8):
            name = f"arm_{side}_link{index}_joint"
            joint_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, name)
            value = np.clip(angle, *model.jnt_range[joint_id])
            data.qpos[model.jnt_qposadr[joint_id]] = value
            q[reference.joints[reference.getJointId(name)].idx_q] = value
    pin.framesForwardKinematics(reference, reference_data, q)
    mujoco.mj_forward(model, data)
    for name in (
        "body_face",
        "arm_left_link7",
        "arm_right_link7",
        "left_camera_link",
        "right_camera_link",
    ):
        expected = reference_data.oMf[reference.getFrameId(name)]
        actual = data.body(name)
        np.testing.assert_allclose(actual.xpos, expected.translation, atol=1e-8)
        np.testing.assert_allclose(actual.xmat.reshape(3, 3), expected.rotation, atol=1e-8)


def test_missing_mesh_fails_with_path(tmp_path):
    urdf = tmp_path / "missing.urdf"
    urdf.write_text(
        '<robot name="missing"><link name="base"><visual><geometry>'
        '<mesh filename="missing.stl"/></geometry></visual></link></robot>'
    )
    with pytest.raises(FileNotFoundError, match="missing.stl"):
        load_model(urdf)
