"""Verify the assumed camera geometry and the feasibility of the demo path."""

import mujoco
import numpy as np
import pytest
from preview_calibration_motion import (
    build_scene,
    camera_pose,
    make_plan,
    minimum_distance,
    project_board,
    trajectory,
)


def test_board_distance_accounts_for_height_and_image_margin():
    assert minimum_distance(60, occupancy=0.8) == pytest.approx(0.8660254038)
    assert minimum_distance(70, occupancy=0.8) == pytest.approx(0.714074)


def test_projection_of_front_facing_board():
    # Optical axes: x right, y down, z forward.
    corners = np.array([[-0.4, -0.3, 1], [0.4, -0.3, 1], [0.4, 0.3, 1], [-0.4, 0.3, 1]])
    pixels = project_board(np.zeros(3), np.eye(3), corners, hfov_deg=90)
    np.testing.assert_allclose(pixels, [[192, 144], [448, 144], [448, 336], [192, 336]])


@pytest.fixture(scope="module")
def scene_and_plan():
    model = build_scene()
    home, samples = make_plan(model)
    return model, home, samples


def test_cameras_are_inward_at_zero_pose_and_hands_are_removed(scene_and_plan):
    model, _, _ = scene_and_plan
    data = mujoco.MjData(model)
    mujoco.mj_forward(model, data)
    assert data.body("demo_left_optical").xpos[1] < data.body("arm_left_link7").xpos[1]
    assert data.body("demo_right_optical").xpos[1] > data.body("arm_right_link7").xpos[1]
    for name in ("palm_link", "r_palm_link"):
        assert mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, name) == -1


def test_stops_and_intermediate_poses_keep_board_in_frame_and_respect_limits(scene_and_plan):
    model, home, samples = scene_and_plan
    assert len(samples) == 50
    assert [s.side for s in samples[:25]] == ["left"] * 25
    data = mujoco.MjData(model)
    limited = np.flatnonzero(model.jnt_limited)
    for elapsed in np.arange(0, 100, 0.2):
        qpos, index, _ = trajectory(home, samples, elapsed)
        q = qpos[model.jnt_qposadr[limited]]
        assert np.all(q >= model.jnt_range[limited, 0])
        assert np.all(q <= model.jnt_range[limited, 1])
        data.qpos[:] = qpos
        mujoco.mj_forward(model, data)
        pixels = project_board(*camera_pose(data, samples[index].side))
        assert np.all(pixels >= [0, 0]) and np.all(pixels <= [640, 480])
    np.testing.assert_array_equal(trajectory(home, samples, 101)[0], samples[-1].qpos)


def test_rotation_excitation_is_not_single_axis(scene_and_plan):
    from scipy.spatial.transform import Rotation

    _, _, samples = scene_and_plan
    for side in ("left", "right"):
        rotations = [s.camera_rotation for s in samples if s.side == side]
        vectors = np.array(
            [Rotation.from_matrix(rotations[0].T @ r).as_rotvec() for r in rotations[1:]]
        )
        assert np.linalg.svd(vectors, compute_uv=False)[-1] > 0.1
