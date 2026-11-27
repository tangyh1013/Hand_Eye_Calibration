"""Head optics and target geometry fitted to recorded images for planning.

The valid polygon is a conservative envelope of observed fitting corners, not
an assertion that the physical sensor is polygon-shaped. Unobserved pixels are
excluded from new targets and shaded in simulated camera views.
"""

import hashlib
import json
from pathlib import Path

import cv2
import mujoco
import numpy as np

from sim.Head_calibration.head_camera_scene import (
    WIDTH,
    HEIGHT,
    EYES,
    OUTLINE_LOCAL,
    HeadRenderer,
    board_points,
    build_scene as nominal_scene,
)
from sim.Head_calibration.head_camera_motion import (
    SceneChecks,
    HeadMotion,
    move_duration,
)
from sim.Head_calibration.head_camera_scene import JOINT_NAMES
from sim.Head_calibration.head_camera_site_limits import (
    SITE_CONSTRAINTS,
    RIGHT_J6_UPPER_RAD,
)
from sim.common.cubemap import FACE_DIRECTIONS, face_rotation

HERE = Path(__file__).resolve().parent
DEFAULT_PROFILE = HERE / "profiles/head_real_20261126.json"
DEFAULT_ALIGNED_TRAJECTORY = (
    HERE.parents[1] / "output/sim/Head_calibration/artifacts/head_right_real_aligned_20261126/trajectory.json"
)


def project_optical(points, K, D):
    points = np.asarray(points, dtype=float)
    radius = np.linalg.norm(points[..., :2], axis=-1)
    theta = np.arctan2(radius, points[..., 2])
    distorted = theta.copy()
    for i, coefficient in enumerate(D):
        distorted += coefficient * theta ** (2 * i + 3)
    scale = np.divide(
        distorted, radius, out=np.zeros_like(radius), where=radius > 1e-12
    )
    return points[..., :2] * scale[..., None] * [K[0, 0], K[1, 1]] + [K[0, 2], K[1, 2]]


def read_profile(path=DEFAULT_PROFILE):
    profile = json.loads(Path(path).read_text())
    if profile.get("format") != "sw1_head_real_alignment_v1":
        raise ValueError("Expected a measured head planning-alignment profile")
    if profile["image_size"] != [WIDTH, HEIGHT] or set(profile["cameras"]) != set(EYES):
        raise ValueError("Profile must describe both native head images")
    for transform in [
        profile["T_wrist_board"],
        *[c["T_body_camera"] for c in profile["cameras"].values()],
    ]:
        T = np.asarray(transform)
        if T.shape != (4, 4) or not np.isfinite(T).all():
            raise ValueError("Invalid rigid alignment transform")
        np.testing.assert_allclose(T[3], [0, 0, 0, 1], atol=1e-10)
        np.testing.assert_allclose(T[:3, :3].T @ T[:3, :3], np.eye(3), atol=1e-9)
        if np.linalg.det(T[:3, :3]) < 0:
            raise ValueError("Reflected alignment frame")
    for eye in EYES:
        CameraProjection(profile, eye)
    return profile


class CameraProjection:
    def __init__(self, profile, eye, width=WIDTH, height=HEIGHT):
        self.width, self.height = int(width), int(height)
        record = profile["cameras"][eye]
        self.K = np.array(record["K"], dtype=float)
        self.D = np.array(record["D"], dtype=float)
        if (
            self.K.shape != (3, 3)
            or self.D.shape != (2,)
            or not np.isfinite(np.r_[self.K.ravel(), self.D]).all()
        ):
            raise ValueError("Invalid fitted camera parameters")
        if min(self.K[0, 0], self.K[1, 1]) <= 0:
            raise ValueError("Focal lengths must be positive")
        scale = np.array([width / WIDTH, height / HEIGHT])
        self.K[0, 0] *= scale[0]
        self.K[1, 1] *= scale[1]
        self.K[:2, 2] = (self.K[:2, 2] + 0.5) * scale - 0.5
        self.polygon = (
            np.asarray(record["observed_corner_envelope_px"]) + 0.5
        ) * scale - 0.5
        theta = np.linspace(0, np.pi, 2000)
        derivative = 1 + 3 * self.D[0] * theta**2 + 5 * self.D[1] * theta**4
        if derivative.min() <= 0:
            raise ValueError("Fitted lens is not invertible on the rendered ray domain")

    def project(self, points, position, rotation):
        return project_optical(
            (np.asarray(points) - position) @ rotation, self.K, self.D
        )

    def rays(self):
        x, y = np.meshgrid(np.arange(self.width), np.arange(self.height))
        xy = (np.stack([x, y], axis=-1) - self.K[:2, 2]) / [self.K[0, 0], self.K[1, 1]]
        radius = np.linalg.norm(xy, axis=-1)
        theta = radius.copy()
        for _ in range(14):
            k1, k2 = self.D
            theta -= (theta + k1 * theta**3 + k2 * theta**5 - radius) / (
                1 + 3 * k1 * theta**2 + 5 * k2 * theta**4
            )
        scale = np.divide(
            np.sin(theta), radius, out=np.ones_like(radius), where=radius > 1e-12
        )
        return np.dstack([xy * scale[..., None], np.cos(theta)])

    def mask(self):
        mask = np.zeros((self.height, self.width), np.uint8)
        cv2.fillConvexPoly(mask, np.rint(self.polygon).astype(np.int32), 1)
        return mask


def profile_metadata(profile):
    canonical = json.dumps(profile, sort_keys=True, separators=(",", ":")).encode()
    return {
        "model": "empirical_two_coefficient_fisheye",
        "resolution": [WIDTH, HEIGHT],
        "profile_sha256_canonical": hashlib.sha256(canonical).hexdigest(),
        "final_calibration": False,
        "reference_frame": "body_face",
        "valid_region": "fit-only observed-corner convex envelope with planning margin",
    }


def build_scene(profile):
    spec, nominal_model, nominal_data = nominal_scene()
    bodies = {b.name: b for b in spec.bodies}
    T = np.asarray(profile["T_wrist_board"])
    board = bodies["right_calibration_board"]
    board.pos[:] = T[:3, 3]
    mujoco.mju_mat2Quat(board.quat, T[:3, :3].ravel())
    geoms = {g.name: g for g in spec.geoms}
    # Keep the wrist collar anchored, and connect the approximate supports to
    # the repositioned frame instead of leaving disconnected support bars.
    for index, offset in enumerate((-1, 1)):
        start = np.array([-0.008 + offset * 0.05, 0.034, 0.017])
        end = T[:3, :3] @ [-offset * 0.05, -0.05, 0] + T[:3, 3]
        bar = geoms[f"right_bracket_arm_{index}"]
        bar.pos[:] = (start + end) / 2
        bar.size[2] = np.linalg.norm(end - start) / 2
        mujoco.mju_quatZ2Vec(bar.quat, end - start)
    cameras = {c.name: c for c in spec.cameras}
    body = nominal_data.body("body_face")
    for eye in EYES:
        housing = nominal_data.body(f"{eye}_front_camera_link")
        Rh = housing.xmat.reshape(3, 3)
        Rb = body.xmat.reshape(3, 3)
        measured = np.asarray(profile["cameras"][eye]["T_body_camera"])
        local_R = Rh.T @ Rb @ measured[:3, :3]
        local_p = Rh.T @ (body.xpos + Rb @ measured[:3, 3] - housing.xpos)
        for face, direction in FACE_DIRECTIONS.items():
            camera = cameras[f"head_{eye}_{face}"]
            camera.pos[:] = local_p
            mujoco.mju_mat2Quat(
                camera.quat, (local_R @ face_rotation(direction)).ravel()
            )
    # The CAD head shell has no transparent lens aperture. Estimated pupils may
    # lie behind that surface. Optical rendering/rays omit this shell only;
    # robot/world rendering and ALL collision contype/conaffinity remain intact.
    # Targets additionally must stay in the empirically visible image envelope.
    for geom in spec.geoms:
        if geom.parent.name == "body_face":
            geom.group = 5
    model = spec.compile()
    data = mujoco.MjData(model)
    mujoco.mj_forward(model, data)
    return spec, model, data


class AlignedChecks(SceneChecks):
    def __init__(self, model, data, profile):
        super().__init__(model, data)
        self.profile = profile
        self.projections = {eye: CameraProjection(profile, eye) for eye in EYES}
        self.clearance = {
            eye: cv2.distanceTransform(p.mask(), cv2.DIST_L2, cv2.DIST_MASK_PRECISE)
            for eye, p in self.projections.items()
        }
        self.ray_groups[5] = 0
        self.rules = profile["planning"]

    def capture(self, q, full=True):
        if not self.within_limits(q):
            return None
        self.data.qpos[:] = q
        mujoco.mj_kinematics(self.model, self.data)
        body = self.data.body("right_calibration_board")
        center, rotation = body.xpos.copy(), body.xmat.reshape(3, 3).copy()
        points, outline = (
            board_points(self.data),
            board_points(self.data, OUTLINE_LOCAL),
        )
        metrics = {}
        for eye, (position, cam_rotation) in self.cameras.items():
            projection = self.projections[eye]
            delta = position - center
            distance = np.linalg.norm(delta)
            if not 0.18 <= distance <= 0.85:
                return None
            cosine = float(np.dot(-rotation[:, 2], delta / distance))
            if cosine < np.cos(np.deg2rad(self.rules["maximum_incidence_deg"])):
                return None
            edge = projection.project(outline, position, cam_rotation)
            if np.any(edge < 24) or np.any(edge > [WIDTH - 25, HEIGHT - 25]):
                return None
            pixels = projection.project(points, position, cam_rotation)
            indices = np.rint(pixels).astype(int)
            if np.any(indices < 0) or np.any(indices >= [WIDTH, HEIGHT]):
                return None
            clearance = self.clearance[eye][indices[:, 1], indices[:, 0]].min()
            if clearance < self.rules["observed_envelope_margin_px"]:
                return None
            grid = pixels.reshape(8, 11, 2)
            spacing = min(
                np.linalg.norm(np.diff(grid, axis=0), axis=2).min(),
                np.linalg.norm(np.diff(grid, axis=1), axis=2).min(),
            )
            if spacing < self.rules["minimum_corner_spacing_px"]:
                return None
            metrics[eye] = {
                "distance_m": float(distance),
                "incidence_deg": float(np.rad2deg(np.arccos(np.clip(cosine, -1, 1)))),
                "min_corner_spacing_px": float(spacing),
                "validated_region_clearance_px": float(clearance),
                "corners": pixels,
                # The existing greedy selector consumes outline. For this plan
                # the selection footprint is observed inner corners, not white margin.
                "outline": cv2.convexHull(pixels.astype(np.float32)).reshape(-1, 2),
            }
        if full and (
            not self.collision_free(q)
            or not all(
                self.visible(position, points) for position, _ in self.cameras.values()
            )
        ):
            return None
        return {
            "q": np.array(q).copy(),
            "position": center,
            "rotation": rotation,
            "metrics": metrics,
        }


class AlignedRenderer:
    def __init__(self, model, profile, width=WIDTH, height=HEIGHT, face_size=1280):
        self.renderers = {}
        self.segmenters = {}
        self.masks = {}
        for eye in EYES:
            projection = CameraProjection(profile, eye, width, height)
            renderer = HeadRenderer(model, projection, face_size)
            renderer.options.geomgroup[5] = 0
            self.renderers[eye] = renderer
            self.masks[eye] = projection.mask().astype(bool)
        # Object IDs must never be multisample-averaged: NVIDIA can otherwise
        # produce mixed RGB IDs outside MuJoCo's segmentation lookup table.
        # Keep antialiasing for RGB and use separate zero-MSAA ID buffers.
        samples = model.vis.quality.offsamples
        try:
            model.vis.quality.offsamples = 0
            for eye in EYES:
                renderer = HeadRenderer(model, self.renderers[eye].projection, face_size)
                renderer.options.geomgroup[5] = 0
                self.segmenters[eye] = renderer
        finally:
            model.vis.quality.offsamples = samples

    def render(self, data, eye, segmentation=False):
        renderer = self.segmenters[eye] if segmentation else self.renderers[eye]
        image = renderer.render(data, eye, segmentation)
        image[~self.masks[eye]] = 0 if segmentation else 45
        return image

    def close(self):
        for renderer in [*self.renderers.values(), *self.segmenters.values()]:
            renderer.close()


class AlignedMotion(HeadMotion):
    """Use the shared quintic sampler after checking the empirical plan schema."""

    def __init__(self, path, model):
        self.path = Path(path)
        self.plan = json.loads(self.path.read_text())
        if (
            self.plan.get("format") != "sw1_right_arm_head_calibration_aligned_v1"
            or self.plan.get("simulation_only") is not True
        ):
            raise ValueError("Expected a simulation-only empirical head plan")
        for key in ("scene", "alignment_profile"):
            file = self.path.parent / self.plan[key]
            if (
                hashlib.sha256(file.read_bytes()).hexdigest()
                != self.plan[key + "_sha256"]
            ):
                raise ValueError(f"Verified {key} changed")
        self.profile = read_profile(self.path.parent / self.plan["alignment_profile"])
        if self.plan["camera_assumptions"] != profile_metadata(self.profile):
            raise ValueError("Empirical camera profile does not match the trajectory")
        if (
            self.plan["joint_names"] != JOINT_NAMES
            or [model.joint(i).name for i in range(model.njnt)] != JOINT_NAMES
        ):
            raise ValueError("The empirical trajectory may move only the right arm")
        if self.plan["site_constraints"] != SITE_CONSTRAINTS:
            raise ValueError("Site constraints changed")
        self.segments = self.plan["segments"]
        self.targets = np.asarray([s["target_qpos"] for s in self.segments])
        self.moves = np.asarray([s["move_s"] for s in self.segments])
        self.holds = np.asarray([s["hold_s"] for s in self.segments])
        if (
            self.targets.shape != (len(self.segments), 7)
            or not np.isfinite(self.targets).all()
            or not np.isfinite(self.moves).all()
            or not np.isfinite(self.holds).all()
            or np.any(self.moves <= 0)
            or np.any(self.holds < 0)
            or np.any(self.targets < model.jnt_range[:, 0] + 0.04)
            or np.any(self.targets > model.jnt_range[:, 1] - 0.04)
            or np.any(self.targets[:, 5] > RIGHT_J6_UPPER_RAD)
        ):
            raise ValueError("Unsafe or invalid empirical trajectory")
        initial = np.asarray(self.plan["initial_qpos"])
        np.testing.assert_allclose(initial, np.zeros(7), atol=1e-12)
        np.testing.assert_allclose(self.targets[-1], initial, atol=1e-12)
        self.origins = np.vstack([initial, self.targets[:-1]])
        for origin, target, duration, segment in zip(
            self.origins, self.targets, self.moves, self.segments
        ):
            if duration + 1e-8 < move_duration(origin, target):
                raise ValueError(
                    "Empirical trajectory exceeds velocity/acceleration limits"
                )
            if segment["capture"] is not None and segment["hold_s"] != 2.0:
                raise ValueError("Every capture must retain a two second dwell")
        self.ends = np.cumsum(self.moves + self.holds)
        self.starts = np.r_[0, self.ends[:-1]]
        self.duration = float(self.ends[-1])
        np.testing.assert_allclose(self.duration, self.plan["total_duration_s"])
