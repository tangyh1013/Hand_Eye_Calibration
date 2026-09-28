"""View the SDK URDF in MuJoCo without connecting to robot hardware.

This is a fixed-base kinematic viewer: UI joint edits update forward kinematics,
but no dynamics steps or robot commands are executed.
"""

from __future__ import annotations

import argparse
import logging
import os
import time
import xml.etree.ElementTree as ET
from pathlib import Path

import mujoco
import numpy as np

LOGGER = logging.getLogger(__name__)
DEFAULT_URDF = (
    Path(__file__).resolve().parents[3]
    / "Stark/stark_sdk_py/src/stark_sdk_py/descriptor/scout_w1"
    / "scout_w1_hand2_urdf/urdf/scout_w1_0603_with_cameras.urdf"
)
FRAME_NAMES = ("body_face", "left_camera_link", "right_camera_link")


def resolve_mesh(filename: str, urdf_path: Path) -> Path:
    """Resolve relative paths and this model's ROS package URIs."""
    if filename.startswith("package://"):
        package_name, relative_path = filename.removeprefix("package://").split("/", 1)
        for directory in urdf_path.parents:
            manifest = directory / "package.xml"
            if manifest.is_file() and ET.parse(manifest).findtext("name") == package_name:
                path = directory / relative_path
                break
        else:
            raise FileNotFoundError(f"Cannot resolve URDF package: {filename}")
    else:
        path = urdf_path.parent / filename
    return path.resolve(strict=True)


def load_spec(urdf_path: Path) -> mujoco.MjSpec:
    """Import visual geometry and retain named fixed frames in a preview model.

    Collision geometry is omitted to avoid overlapping visual/collision meshes.
    All changes apply only to an in-memory copy; source files are never edited.
    """
    urdf_path = urdf_path.expanduser().resolve(strict=True)
    root = ET.parse(urdf_path).getroot()
    if root.tag != "robot":
        raise ValueError(f"Expected a URDF <robot> root: {urdf_path}")
    for link in root.findall("link"):
        for collision in link.findall("collision"):
            link.remove(collision)
    for mesh in root.findall(".//mesh"):
        mesh.set("filename", str(resolve_mesh(mesh.attrib["filename"], urdf_path)))
    extension = root.find("mujoco")
    if extension is None:
        extension = ET.SubElement(root, "mujoco")
    compiler = extension.find("compiler")
    if compiler is None:
        compiler = ET.SubElement(extension, "compiler")
    compiler.attrib.update(fusestatic="false", discardvisual="false", strippath="false")
    # Edit the parsed spec directly: an XML export/reimport rounds transforms.
    spec = mujoco.MjSpec.from_string(ET.tostring(root, encoding="unicode"))
    for geom in spec.geoms:
        geom.contype = 0
        geom.conaffinity = 0
        geom.group = 0
    spec.worldbody.add_geom(
        name="floor",
        type=mujoco.mjtGeom.mjGEOM_PLANE,
        size=[3, 3, 0.05],
        rgba=[0.20, 0.23, 0.27, 1],
        contype=0,
        conaffinity=0,
        group=2,
    )
    spec.worldbody.add_light(
        pos=[1, -2, 3],
        dir=[-0.3, 0.4, -1],
        type=mujoco.mjtLightType.mjLIGHT_DIRECTIONAL,
    )
    for name in FRAME_NAMES:
        body = spec.body(name)
        if body is None:
            continue
        for axis, endpoint, color in (
            ("x", [0.10, 0, 0], [1, 0.2, 0.2, 1]),
            ("y", [0, 0.10, 0], [0.2, 0.9, 0.3, 1]),
            ("z", [0, 0, 0.10], [0.2, 0.4, 1, 1]),
        ):
            body.add_site(
                name=f"{name}_{axis}",
                type=mujoco.mjtGeom.mjGEOM_CAPSULE,
                fromto=[0, 0, 0, *endpoint],
                size=[0.002, 0, 0],
                rgba=color,
                group=3,
            )
    return spec


def load_model(urdf_path: Path) -> mujoco.MjModel:
    """Compile the preview scene without changing source model files."""
    model = load_spec(urdf_path).compile()
    model.opt.gravity[:] = 0
    model.vis.global_.offwidth = 1280
    model.vis.global_.offheight = 960
    return model


def make_camera(model: mujoco.MjModel) -> mujoco.MjvCamera:
    """Frame the robot using the model's compiled bounds."""
    camera = mujoco.MjvCamera()
    mujoco.mjv_defaultCamera(camera)
    camera.lookat[:] = model.stat.center
    camera.distance = 1.6 * model.stat.extent
    camera.azimuth = 135
    camera.elevation = -15
    return camera


def save_screenshot(model: mujoco.MjModel, data: mujoco.MjData, path: Path) -> None:
    """Render a PNG using the selected MuJoCo OpenGL backend."""
    from PIL import Image

    path.parent.mkdir(parents=True, exist_ok=True)
    with mujoco.Renderer(model, height=960, width=1280) as renderer:
        renderer.update_scene(data, camera=make_camera(model))
        Image.fromarray(renderer.render()).save(path)
    LOGGER.info("Saved screenshot: %s", path.resolve())


def show_viewer(model: mujoco.MjModel, data: mujoco.MjData) -> None:
    """Keep joint-slider edits visible without advancing physical simulation."""
    import mujoco.viewer

    if not os.environ.get("DISPLAY") and not os.environ.get("WAYLAND_DISPLAY"):
        raise RuntimeError("No desktop display; use --check or MUJOCO_GL=egl with --screenshot")
    with mujoco.viewer.launch_passive(model, data, show_left_ui=True, show_right_ui=True) as viewer:
        with viewer.lock():
            camera = make_camera(model)
            viewer.cam.lookat[:] = camera.lookat
            viewer.cam.distance = camera.distance
            viewer.cam.azimuth = camera.azimuth
            viewer.cam.elevation = camera.elevation
        LOGGER.info("Viewer ready. Expand 'Joint' to edit poses; close the window to exit.")
        while viewer.is_running():
            start = time.monotonic()
            viewer.sync()
            with viewer.lock():
                mujoco.mj_forward(model, data)
            time.sleep(max(0.0, 1.0 / 60.0 - (time.monotonic() - start)))


def main() -> None:
    """Run the viewer, validate the model, or save an offscreen image."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--urdf", type=Path, default=DEFAULT_URDF, help="Source URDF path")
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--check", action="store_true", help="Compile and check without a window")
    mode.add_argument("--screenshot", type=Path, help="Save a PNG and exit")
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")
    model = load_model(args.urdf)
    data = mujoco.MjData(model)
    mujoco.mj_forward(model, data)
    if not np.isfinite(data.xpos).all() or not np.isfinite(data.xmat).all():
        raise ValueError("Non-finite model frame placements")
    LOGGER.info(
        "MuJoCo %s: %d bodies, %d joints, %d geoms; fixed-base kinematic preview",
        mujoco.__version__,
        model.nbody - 1,
        model.njnt,
        model.ngeom,
    )
    if args.screenshot:
        save_screenshot(model, data, args.screenshot)
    elif not args.check:
        show_viewer(model, data)


if __name__ == "__main__":
    main()
