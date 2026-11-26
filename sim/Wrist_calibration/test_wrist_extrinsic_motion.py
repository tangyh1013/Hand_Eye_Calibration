import numpy as np
import mujoco

from sim.Wrist_calibration.wrist_camera_preview import nominal_rays, project_points
from sim.Wrist_calibration.camera_geometry import camera_assumptions, validate_manifest, GEOMETRY_REVISION, VIEW_CONSTRAINTS
from sim.Wrist_calibration.wrist_extrinsic_motion import build_scene, WristExtrinsicChecks


def test_native_rays_project_back_to_native_pixel_centres():
    rays = nominal_rays(1632, 1264)
    xy = np.array([[0, 0], [800, 600], [1631, 1263], [200, 1150]])
    pixels = project_points(rays[xy[:, 1], xy[:, 0]], np.zeros(3), np.eye(3), 1632, 1264)
    np.testing.assert_allclose(pixels, xy, atol=1e-8)
    manifest = {"geometry_revision": GEOMETRY_REVISION, "calibration_task": "wrist_extrinsic_only",
                "camera_assumptions": camera_assumptions(1632, 1264), "view_constraints": VIEW_CONSTRAINTS}
    validate_manifest(manifest)


def test_wrist_path_applies_right_j6_cap_and_keeps_other_arm_fixed():
    _, model, data = build_scene()
    checks = WristExtrinsicChecks(model, data)
    q = np.zeros(14)
    assert checks.pose(q)
    q[12] = np.deg2rad(22.1)
    assert not checks.pose(q)
    q[:] = 0
    q[7] = 0.1
    assert checks.capture(q, "left") is None


def test_candidate_camera_pose_follows_the_articulated_wrist():
    from sim.Wrist_calibration.wrist_camera_preview import camera_pose
    _, model, data = build_scene()
    checks = WristExtrinsicChecks(model, data)
    origin = camera_pose(data, "left")[0]
    q = np.zeros(14)
    q[0] = -0.1
    checks.capture(q, "left", full=False)
    position, rotation = camera_pose(data, "left")
    mujoco.mj_forward(model, data)
    expected_position, expected_rotation = camera_pose(data, "left")
    np.testing.assert_allclose(position, expected_position, atol=1e-12)
    np.testing.assert_allclose(rotation, expected_rotation, atol=1e-12)
    assert np.linalg.norm(position - origin) > 0.01


def test_live_coverage_counts_stops_and_rebuilds_after_seeking():
    from sim.Wrist_calibration.view_wrist_extrinsic_motion import CaptureCoverage
    corners = [[100, 100], [200, 100], [200, 200], [100, 200]]
    def stop(side, t, use):
        return {"side": side, "capture": {"time_s": t, "use": use, "detected_corners_px": corners}}
    display = CaptureCoverage({"segments": [stop("left", 2, "fit"), stop("left", 3, "validation"), stop("right", 5, "fit")]})
    display.update(4)
    assert display.stops == {"left": 1, "right": 0}
    assert display.counts["left"][150, 150] == 1
    display.update(6)
    assert display.stops == {"left": 1, "right": 1}
    display.update(1)
    assert display.stops == {"left": 0, "right": 0}
    assert not np.any(display.counts["left"])
