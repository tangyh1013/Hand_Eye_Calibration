"""Geometry regressions for the right-arm target / fixed head camera setup."""

import mujoco
import numpy as np
import pytest
import cv2

from sim.Head_calibration.head_camera_scene import (
    EYES,
    FOV_HVD,
    JOINT_NAMES,
    FisheyeProjection,
    build_scene,
    camera_pose,
)
from sim.Head_calibration.head_camera_motion import SceneChecks, move_duration, V_MAX, A_MAX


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


def test_site_cap_applies_to_search_cache_and_preview_geometry(scene, tmp_path):
    import json
    from sim.Head_calibration.head_camera_site_limits import RIGHT_J6_UPPER_RAD
    from sim.Head_calibration.plan_head_camera_motion import candidates

    model, data = scene
    checks = SceneChecks(model, data)
    assert checks.hi[5] == RIGHT_J6_UPPER_RAD
    assert checks.lo[5] == model.jnt_range[5, 0] + 0.04
    # Former capture 008 is geometrically visible but J6=23.1 degrees exceeds
    # the new planning envelope. Even the cheap geometry pass must reject it.
    old_capture = np.array([
        -1.7768907071091236, 0.09572940556146214, 1.1279848892614244,
        -0.14146416841819875, 1.5285870084110647, 0.4032408498574048,
        0.14119266124069685,
    ])
    assert checks.capture(old_capture, full=False) is None
    assert not checks.collision_free(old_capture)
    assert not checks.path(np.zeros(7), old_capture)
    cache = tmp_path / "legacy_candidates.npz"
    np.savez(cache, q=[old_capture], samples=1, optics=json.dumps(checks.projection.metadata()))
    assert candidates(checks, power=1, cache=cache)[0] == []


def test_capped_replay_rejects_old_targets_above_22_degrees(scene, tmp_path):
    import json
    from pathlib import Path
    from sim.Head_calibration.head_camera_motion import HeadMotion
    from sim.Head_calibration.head_camera_site_limits import SITE_CONSTRAINTS

    source = Path(__file__).resolve().parents[2] / "output/sim/Head_calibration/artifacts/head_right_motion/trajectory.json"
    raw = json.loads(source.read_text())
    raw["scene"] = str(source.parent / raw["scene"])
    raw["site_constraints"] = SITE_CONSTRAINTS
    path = tmp_path / "claims_capped.json"
    path.write_text(json.dumps(raw))
    with pytest.raises(ValueError, match="J6.*22"):
        HeadMotion(path, scene[0])


def test_saved_scene_preserves_a_capture_near_the_eight_pixel_border():
    from sim.Head_calibration.plan_head_camera_motion import scene_xml

    spec, original, data = build_scene()
    # Replanned capture 084 is 0.00027 px inside the required border. The default
    # six-significant-digit XML writer moves it 0.00043 px across that border.
    q = np.array([
        -1.047457184297906, 0.09648697945046698, 1.722089872096342,
        -0.18752028550719274, 1.6723054039772127, -0.016817124438841487,
        -0.0869170647222762,
    ])
    assert SceneChecks(original, data).capture(q) is not None
    loaded = mujoco.MjModel.from_xml_string(scene_xml(spec))
    for field in ("body_pos", "body_quat", "cam_pos", "cam_quat"):
        np.testing.assert_allclose(getattr(loaded, field), getattr(original, field), rtol=0, atol=1e-14)
    assert SceneChecks(loaded, mujoco.MjData(loaded)).capture(q) is not None


def test_quintic_timing_respects_speed_and_acceleration():
    delta = np.array([1.1, 0.3, -0.7, 0.4, 0.1, 0.2, -0.2])
    duration = move_duration(np.zeros(7), delta)
    u = np.linspace(0, 1, 2001)
    speed = 30 * u * u * (1 - u) ** 2 / duration
    acceleration = 60 * u * (1 - u) * (1 - 2 * u) / duration**2
    assert np.max(np.abs(speed[:, None] * delta)) <= V_MAX + 1e-9
    assert np.max(np.abs(acceleration[:, None] * delta)) <= A_MAX + 1e-7


def test_coverage_counts_fit_stops_separately_and_rewinds(tmp_path):
    from sim.Head_calibration.head_camera_coverage import CoverageTimeline, heatmap

    captures = []
    for i, use in enumerate(("fit", "validation", "fit")):
        views = {}
        for eye in EYES:
            mask = np.zeros((1264, 1632), np.uint8)
            if eye == "left":
                mask[:20, 10 * i : 10 * i + 30] = 255
            else:
                mask[100:110, 100 : 100 + 10 * (i + 1)] = 255
            path = tmp_path / f"{eye}_{i}.png"
            cv2.imwrite(str(path), mask)
            x = 200 + i * 10
            views[eye] = {
                "mask": path.name,
                "detection": {
                    "detected_corners_px": [
                        [x, 200],
                        [x + 20, 200],
                        [x + 20, 220],
                        [x, 220],
                    ]
                },
            }
        captures.append({"use": use, "time_s": i + 1, "views": views})
    timeline = CoverageTimeline(tmp_path, captures)
    timeline.update(2.5)
    assert timeline.completed == 1
    assert timeline.counts["left"].sum() == 600
    assert timeline.counts["right"].sum() == 100
    timeline.update(3)
    assert timeline.completed == 2
    assert (timeline.counts["left"] > 0).sum() == 1000
    assert (timeline.counts["right"] > 0).sum() == 300
    assert timeline.corner_counts["left"].sum() == 882  # Hold-out hull excluded.
    timeline.update(3)
    assert timeline.counts["left"].sum() == 1200  # No double count on redraw.
    timeline.update(1.5)
    assert timeline.completed == 1 and timeline.counts["left"].sum() == 600
    timeline.update(0)
    assert all(not counts.any() for counts in timeline.counts.values())
    assert all(not counts.any() for counts in timeline.corner_counts.values())
    np.testing.assert_array_equal(
        heatmap(np.array([[0, 1, 4, 8]], np.uint16))[0, 2],
        heatmap(np.array([[0, 1, 4, 8]], np.uint16))[0, 3],
    )


def test_selection_does_not_repeat_an_approximate_footprint(monkeypatch, tmp_path):
    """A frame-occlusion mismatch must not keep winning over a new image region."""
    from types import SimpleNamespace
    from sim.Head_calibration import plan_head_camera_motion as planner

    footprints = np.zeros((3, 2, 160 * 124), np.uint8)
    footprints[:2, :, :1000] = 1  # Two poses project to the same image region.
    footprints[2, :, 1500:1800] = 1
    monkeypatch.setattr(
        planner, "pack_footprints", lambda pool: np.packbits(footprints, axis=2)
    )
    pool = [
        {
            "q": np.full(7, i),
            "position": np.array([i * 0.01, 0, 0]),
            "rotation": np.eye(3),
        }
        for i in range(3)
    ]

    def capture(output, number, use, point, renderer, checks):
        # Actual visible plate can be smaller than the approximate aperture.
        return {"use": use}, {eye: np.zeros((1264, 1632), bool) for eye in EYES}

    monkeypatch.setattr(planner, "save_capture", capture)
    checks = SimpleNamespace(connect=lambda origin, target, **kwargs: [origin, target])
    selected, _ = planner.select(pool, checks, None, tmp_path, 2, 2, 0)
    assert [p["q"][0] for p in selected] == [0, 2]
