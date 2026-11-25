"""Geometry regressions for the right-arm target / fixed head camera setup."""

import mujoco
import numpy as np
import pytest

from head_camera_scene import (
    EYES,
    FOV_HVD,
    JOINT_NAMES,
    FisheyeProjection,
    build_scene,
    camera_pose,
)
from head_camera_motion import SceneChecks, move_duration, V_MAX, A_MAX


@pytest.fixture(scope="module")
def scene():
    return build_scene()[1:]


def test_projection_hvd_edges_and_round_trip():
    projection = FisheyeProjection(1632, 1264)
    h, v, d = np.deg2rad(FOV_HVD) / 2
    rays = np.array([[np.sin(h), 0, np.cos(h)], [0, np.sin(v), np.cos(v)]])
    pixels = projection.project(rays, np.zeros(3), np.eye(3))
    np.testing.assert_allclose(pixels, [[1631.5, 631.5], [815.5, 1263.5]], atol=1e-9)
    radial = np.linalg.norm(projection.scale)
    np.testing.assert_allclose(radial, d * (1 + projection.k * d * d), atol=1e-10)
    inverse = projection.rays()[::91, ::101]
    pixels = projection.project(inverse, np.zeros(3), np.eye(3))
    x, y = np.meshgrid(np.arange(0, 1632, 101), np.arange(0, 1264, 91))
    np.testing.assert_allclose(pixels, np.stack([x, y], axis=-1), atol=1e-8)
    assert inverse[0, 0, 2] < 0  # Diagonal FOV exceeds 180 degrees.


def test_only_right_arm_moves_and_head_is_fixed(scene):
    model, data = scene
    assert [model.joint(i).name for i in range(model.njnt)] == JOINT_NAMES
    data.qpos[:] = 0
    mujoco.mj_forward(model, data)
    fixed = ["body_face", "left_calibration_board", "l_wrist", "arm_link3_l"]
    before = {
        name: (data.body(name).xpos.copy(), data.body(name).xmat.copy())
        for name in fixed
    }
    optics = {eye: camera_pose(data, eye) for eye in EYES}
    original_board = data.body("right_calibration_board").xpos.copy()
    data.qpos[:] = [0.2, -0.3, 0.15, 0.2, 0.1, -0.1, 0.2]
    mujoco.mj_forward(model, data)
    assert (
        np.linalg.norm(data.body("right_calibration_board").xpos - original_board)
        > 0.01
    )
    for name, (pos, rot) in before.items():
        np.testing.assert_allclose(data.body(name).xpos, pos, atol=1e-12)
        np.testing.assert_allclose(data.body(name).xmat, rot, atol=1e-12)
    for eye in EYES:
        for actual, expected in zip(camera_pose(data, eye), optics[eye]):
            np.testing.assert_allclose(actual, expected, atol=1e-12)


def test_optical_origin_is_not_inside_head_shell(scene):
    model, data = scene
    data.qpos[:] = 0
    mujoco.mj_forward(model, data)
    head = [
        i
        for i in range(model.ngeom)
        if model.body(model.geom_bodyid[i]).name == "body_face"
    ]
    for eye in EYES:
        position, rotation = camera_pose(data, eye)
        assert all(
            mujoco.mj_rayMesh(model, data, g, position, rotation[:, 2]) < 0
            for g in head
        )


def test_known_reachable_board_is_visible_to_both_head_cameras(scene):
    model, data = scene
    checks = SceneChecks(model, data)
    q = np.array(
        [
            0.4364345965,
            -1.5937928068,
            -0.3621793558,
            -0.7446268566,
            1.2991478232,
            -0.3957904891,
            -0.1527070859,
        ]
    )
    assert checks.capture(q) is not None


def test_quintic_timing_respects_speed_and_acceleration():
    delta = np.array([1.1, 0.3, -0.7, 0.4, 0.1, 0.2, -0.2])
    duration = move_duration(np.zeros(7), delta)
    u = np.linspace(0, 1, 2001)
    speed = 30 * u * u * (1 - u) ** 2 / duration
    acceleration = 60 * u * (1 - u) * (1 - 2 * u) / duration**2
    assert np.max(np.abs(speed[:, None] * delta)) <= V_MAX + 1e-9
    assert np.max(np.abs(acceleration[:, None] * delta)) <= A_MAX + 1e-7
