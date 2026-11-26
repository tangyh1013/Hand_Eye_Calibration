"""Fixed nominal head optics and right-arm-only scene for palm-board calibration."""

import cv2
import mujoco
import numpy as np
from scipy.optimize import brentq

from sim.Head_calibration.view_end_board_setup import BOARD_SIZE, build_scene as build_photo_scene
from sim.common.cubemap import FACE_DIRECTIONS, face_rotation

WIDTH, HEIGHT = 1632, 1264
FOV_HVD = np.array([161.0, 129.0, 197.0])
EYES = ("left", "right")
OPTICAL_TO_HOUSING = np.array([[0.0, 0.0, 1.0], [-1.0, 0.0, 0.0], [0.0, -1.0, 0.0]])
JOINT_NAMES = [f"arm_j{i}_r" for i in range(1, 8)]
# The SDK marks CMOS centers about 19.99 mm inside an unperforated head mesh.
# Approximate the entrance pupil 2 mm outside that front surface, rigidly mounted.
# This is a documented optical-mount assumption, not a measured extrinsic.
LENS_OFFSET_HOUSING = np.array([0.022, 0.0, 0.0])


class FisheyeProjection:
    """Nominal r(theta)=theta*(1+k*theta^2); FOV alone does not calibrate optics."""

    def __init__(self, width=WIDTH, height=HEIGHT):
        self.width, self.height = int(width), int(height)
        h, v, d = np.deg2rad(FOV_HVD) / 2

        def radius(theta, k):
            return theta * (1 + k * theta**2)

        self.k = brentq(
            lambda k: radius(d, k) ** 2 - radius(h, k) ** 2 - radius(v, k) ** 2, 0, 1
        )
        self.scale = np.array([radius(h, self.k), radius(v, self.k)])

    def project(self, points, position, rotation):
        optical = (np.asarray(points) - position) @ rotation
        radial = np.linalg.norm(optical[..., :2], axis=-1)
        theta = np.arctan2(radial, optical[..., 2])
        scale = np.divide(
            theta * (1 + self.k * theta**2),
            radial,
            out=np.zeros_like(radial),
            where=radial > 1e-12,
        )
        return (optical[..., :2] * scale[..., None] / self.scale * 0.5 + 0.5) * [
            self.width,
            self.height,
        ] - 0.5

    def rays(self):
        x, y = np.meshgrid(
            (np.arange(self.width) + 0.5) / self.width * 2 - 1,
            (np.arange(self.height) + 0.5) / self.height * 2 - 1,
        )
        x *= self.scale[0]
        y *= self.scale[1]
        radial = np.hypot(x, y)
        theta = radial.copy()
        for _ in range(8):
            theta -= (theta * (1 + self.k * theta**2) - radial) / (
                1 + 3 * self.k * theta**2
            )
        factor = np.divide(
            np.sin(theta), radial, out=np.ones_like(radial), where=radial > 0
        )
        return np.stack((factor * x, factor * y, np.cos(theta)), axis=-1)

    def metadata(self):
        return {
            "resolution": [self.width, self.height],
            "fov_hvd_deg": FOV_HVD.tolist(),
            "radial_model": "r(theta)=theta*(1+k*theta^2)",
            "k": self.k,
            "scale_xy": self.scale.tolist(),
            "measured_intrinsics": False,
            "mount_source": "SDK front CMOS frames; +X forward, -Y image right, -Z image down",
            "optical_to_housing": OPTICAL_TO_HOUSING.tolist(),
            "entrance_pupil_offset_housing_m": LENS_OFFSET_HOUSING.tolist(),
            "measured_optical_mounting": False,
            "offset_reason": "CMOS frames are 19.99 mm inside the solid head mesh; nominal pupil is 2 mm outside",
        }


def rectangle_outline(size, samples=24):
    w, h = np.asarray(size) / 2
    vertices = np.array([[-w, -h, 0], [w, -h, 0], [w, h, 0], [-w, h, 0]])
    return np.concatenate(
        [
            a + np.linspace(0, 1, samples, endpoint=False)[:, None] * (b - a)
            for a, b in zip(vertices, np.roll(vertices, -1, axis=0))
        ]
    )


CORNER_LOCAL = np.c_[
    np.mgrid[0:11, 0:8].T.reshape(-1, 2) * 0.006 - [0.030, 0.021], np.zeros(88)
]
OUTLINE_LOCAL = rectangle_outline(BOARD_SIZE)
OPENING_LOCAL = rectangle_outline(BOARD_SIZE - 0.008)


def build_scene():
    spec, _, _ = build_photo_scene()
    spec.modelname = "SW1_V2_right_arm_head_camera_calibration"
    for joint in list(spec.joints):
        if joint.name.endswith("_l"):
            spec.delete(joint)
    bodies = {body.name: body for body in spec.bodies}
    for eye in EYES:
        housing = bodies[f"{eye}_front_camera_link"]
        for face, direction in FACE_DIRECTIONS.items():
            rotation = OPTICAL_TO_HOUSING @ face_rotation(direction)
            quat = np.empty(4)
            mujoco.mju_mat2Quat(quat, rotation.ravel())
            housing.add_camera(
                name=f"head_{eye}_{face}", pos=LENS_OFFSET_HOUSING, quat=quat, fovy=90
            )
    # Camera markers are annotations, not solid housings. Keep actual robot,
    # hand and holder geometry in collision checks and in the camera images.
    for geom in spec.geoms:
        marker = "camera_link" in geom.parent.name
        if marker:
            geom.group = 4
        solid = not marker and "_square_" not in geom.name
        geom.contype = geom.conaffinity = int(solid)
    spec.visual.global_.offwidth = max(1632, spec.visual.global_.offwidth)
    spec.visual.global_.offheight = max(1632, spec.visual.global_.offheight)
    spec.visual.map.znear = 0.001
    model = spec.compile()
    data = mujoco.MjData(model)
    mujoco.mj_forward(model, data)
    assert model.nq == model.nv == 7
    assert [model.joint(i).name for i in range(7)] == JOINT_NAMES
    return spec, model, data


def camera_pose(data, eye):
    cam = data.camera(f"head_{eye}_front")
    return cam.xpos.copy(), cam.xmat.reshape(3, 3) @ np.diag([1.0, -1.0, -1.0])


def board_points(data, local=CORNER_LOCAL):
    body = data.body("right_calibration_board")
    return local @ body.xmat.reshape(3, 3).T + body.xpos


class HeadRenderer:
    def __init__(self, model, projection=None, face_size=1280):
        self.projection = projection or FisheyeProjection()
        self.options = mujoco.MjvOption()
        self.options.geomgroup[:] = 1
        self.options.geomgroup[4] = 0
        self.options.sitegroup[:] = 0
        self.board_geoms = np.array(
            [
                g
                for g in range(model.ngeom)
                if model.geom(g).name == "right_board_backing"
                or model.geom(g).name.startswith("right_square_")
            ]
        )
        rays = self.projection.rays()
        faces = np.argmax(rays @ np.array(list(FACE_DIRECTIONS.values())).T, axis=-1)
        self.maps = []
        for i, (name, direction) in enumerate(FACE_DIRECTIONS.items()):
            mask = faces == i
            if not mask.any():
                continue
            points = rays[mask] @ face_rotation(direction)
            depth = -points[:, 2]
            uv = np.c_[
                face_size / 2 * points[:, 0] / depth + (face_size - 1) / 2,
                -face_size / 2 * points[:, 1] / depth + (face_size - 1) / 2,
            ]
            # OpenCV remap rows have a 32767-pixel limit; each cube face is
            # sampled as a compact 2D map and then scattered into the image.
            shape = (int(np.ceil(len(uv) / 1024)), 1024)
            padding = shape[0] * shape[1] - len(uv)
            uv = np.pad(uv, ((0, padding), (0, 0)), mode="edge").reshape(*shape, 2)
            self.maps.append(
                (
                    name,
                    mask,
                    uv[..., 0].astype(np.float32),
                    uv[..., 1].astype(np.float32),
                )
            )
        self.renderer = mujoco.Renderer(model, width=face_size, height=face_size)

    def render(self, data, eye, segmentation=False):
        shape = (self.projection.height, self.projection.width)
        image = np.zeros(shape if segmentation else (*shape, 3), dtype=np.uint8)
        if segmentation:
            self.renderer.enable_segmentation_rendering()
        try:
            for face, mask, u, v in self.maps:
                self.renderer.update_scene(
                    data, camera=f"head_{eye}_{face}", scene_option=self.options
                )
                pixels = self.renderer.render()
                if segmentation:
                    pixels = (
                        (pixels[..., 1] == mujoco.mjtObj.mjOBJ_GEOM)
                        & np.isin(pixels[..., 0], self.board_geoms)
                    ).astype(np.uint8)
                sample = cv2.remap(
                    pixels,
                    u,
                    v,
                    cv2.INTER_NEAREST if segmentation else cv2.INTER_LINEAR,
                    borderMode=cv2.BORDER_REPLICATE,
                )
                image[mask] = sample.reshape((-1,) if segmentation else (-1, 3))[
                    : int(mask.sum())
                ]
        finally:
            if segmentation:
                self.renderer.disable_segmentation_rendering()
        return image

    def close(self):
        self.renderer.close()
