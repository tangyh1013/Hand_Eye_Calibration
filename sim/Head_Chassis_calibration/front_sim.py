"""Camera-only reference trajectory: local URDF, four cameras, 12 stations / 96 stops."""

import argparse
import json
from pathlib import Path
import time

import cv2
import mujoco
import numpy as np
from scipy.spatial import ConvexHull

from real.Head_Chassis_calibration.front_plan import (
    CAMERAS,
    INPUT,
    base_pose,
    load_plan,
    quintic,
)
from real.common.motion import digest
from real.common.paths import PROJECT_ROOT
from Offline_calibration.head_chassis_extrinsics.images import Rectifier
from .front_scene import build, corners, optics, projected, set_pose
from .scene import camera_pose, optical_groups, save_scene
from .render import Renderer, camera_panel, overview_options

DEFAULT_OUTPUT = (
    PROJECT_ROOT / "output/sim/Head_Chassis_calibration/front_joint_extrinsics"
)


def write(path, data):
    Path(path).write_text(json.dumps(data, indent=2, allow_nan=False) + "\n")


def save(path, rgb):
    if not cv2.imwrite(str(path), cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)):
        raise OSError(f"Cannot save {path}")


def sample(timeline, t):
    for s in timeline["segments"]:
        dt = t - s["start_s"]
        if dt < s["move_s"] + s["hold_s"]:
            if s["kind"] == "base":
                return quintic(
                    np.array(s["start_base"]), s["target_base"], s["move_s"], dt
                )[0], s["q_rad"]
            return s["base_pose"], quintic(
                np.array(s["start_q_rad"]), s["target_q_rad"], s["move_s"], dt
            )[0]
    s = timeline["segments"][-1]
    return s["base_pose"], s["target_q_rad"]


def validate_geometry(plan, timeline, model, data):
    count = 0
    margins = []
    spacings = []
    projections = optics(plan)
    for segment in timeline["segments"]:
        delta = (
            np.array(segment["target_q_rad"]) - segment["start_q_rad"]
            if segment["kind"] == "waist"
            else np.array(segment["target_base"]) - segment["start_base"]
        )
        # Quintic time sampling has peak slope 1.875; bound the actual step.
        n = max(2, int(np.ceil(1.875 * np.max(np.abs(delta)) / 0.02)) + 1)
        for t in np.linspace(
            segment["start_s"], segment["start_s"] + segment["move_s"], n
        ):
            base, q = sample(timeline, t)
            set_pose(model, data, base, q)
            count += 1
            if np.any(q < plan.limits[:, 0]) or np.any(q > plan.limits[:, 1]):
                raise ValueError("Joint limit")
            for contact in data.contact:
                if contact.dist < -1e-5:
                    names = [
                        model.body(model.geom_bodyid[g]).name for g in contact.geom
                    ]
                    raise ValueError(f"Collision at {t:.3f}s: {names}")
            wheels = np.array(
                [
                    data.body(n).xpos[:2]
                    for n in (
                        "left_front_wheel_link",
                        "right_front_wheel_link",
                        "left_rear_wheel_link",
                        "right_rear_wheel_link",
                    )
                ]
            )
            eq = ConvexHull(wheels).equations
            com = data.subtree_com[model.body("base_link").id, :2]
            margin = float(np.min(-(eq[:, :2] @ com + eq[:, 2])))
            margins.append(margin)
            if margin < 0.04:
                raise ValueError("Static COM outside 40 mm support margin")
    for row in plan.rows:
        set_pose(model, data, base_pose(row["station"]), row["q_rad"])
        for name, uv in projected(data, projections).items():
            if np.any(uv < [5, 5]) or np.any(uv > [1626, 1258]):
                raise ValueError(f"{row['id']} {name}: board cropped")
            grid = uv.reshape(8, 11, 2)
            spacings.append(
                float(
                    min(
                        np.linalg.norm(np.diff(grid, axis=0), axis=2).min(),
                        np.linalg.norm(np.diff(grid, axis=1), axis=2).min(),
                    )
                )
            )
            position, _ = camera_pose(data, name)
            directions = corners(data) - position
            length = np.linalg.norm(directions, axis=1)
            ids = np.empty(88, np.int32)
            distance = np.empty(88)
            mujoco.mj_multiRay(
                model,
                data,
                position,
                (directions / length[:, None]).ravel(),
                optical_groups(name),
                True,
                -1,
                ids,
                distance,
                88,
                5.0,
            )
            blocked = (
                (distance >= 0)
                & (distance < length - 0.0003)
                & (
                    model.geom_bodyid[np.maximum(ids, 0)]
                    != data.body("ground_board").id
                )
            )
            if blocked.any():
                raise ValueError(f"{row['id']} {name}: corner occlusion")
    return dict(
        passed=True,
        path_samples=count,
        maximum_sample_step=0.02,
        min_static_com_margin_m=min(margins),
        min_corner_spacing_px=min(spacings),
        urdf_sha256=digest(plan.urdf),
        source=plan.source,
        limitation="Kinematic visual-CAD collision/COM screening, not dynamic or real-world clearance certification.",
    )


def capture(plan, model, data, output):
    rectifier = Rectifier(plan.nominal)
    frames = []
    renderer = Renderer(model, camera_projections=optics(plan))
    masks = {n: np.zeros((1264, 1632), np.uint8) for n in CAMERAS}
    camera = optics(plan)[CAMERAS[0]].camera
    try:
        for index, row in enumerate(plan.rows):
            set_pose(model, data, base_pose(row["station"]), row["q_rad"])
            frame = {**row, "cameras": {}}
            images = {}
            for name in CAMERAS:
                image = renderer.image(data, name)
                images[name] = image
                path = output / "images" / name / f"{index:03d}.png"
                path.parent.mkdir(parents=True, exist_ok=True)
                save(path, image)
                record, _ = rectifier.detect(cv2.cvtColor(image, cv2.COLOR_RGB2BGR))
                frame["cameras"][name] = {
                    **record,
                    "image": path.relative_to(output).as_posix(),
                    "sha256": digest(path),
                }
                if record["accepted"]:
                    uv = np.array(record["pixels"])
                    rays = np.c_[(uv - rectifier.K[:2, 2]) / [816, 816], np.ones(88)]
                    raw = camera.project_rays(rays)
                    cv2.fillConvexPoly(
                        masks[name],
                        np.rint(cv2.convexHull(raw.astype(np.float32))).astype(
                            np.int32
                        ),
                        1,
                    )
            frames.append(frame)
            if index in (0, 47, 95):
                save(
                    output / f"preview_{index:03d}.png",
                    camera_panel(
                        images,
                        names=CAMERAS,
                        title=f"SIM | station {row['station_id']} | pose {index + 1}/96",
                    ),
                )
            print(
                f"[sim capture] {index + 1}/96 | accepted {sum(r['accepted'] for r in frame['cameras'].values())}/4",
                flush=True,
            )
            write(
                output / "observations.json",
                dict(complete=False, synthetic=True, frames=frames),
            )
    finally:
        renderer.close()
    all_ok = all(r["accepted"] for f in frames for r in f["cameras"].values())
    write(
        output / "observations.json",
        dict(complete=all_ok, synthetic=True, frames=frames),
    )
    tiles = {
        n: np.where(
            mask[:, :, None] > 0,
            np.array([55, 170, 74], np.uint8),
            np.array([55, 55, 55], np.uint8),
        )
        for n, mask in masks.items()
    }
    coverage = {n: float(100 * m.mean()) for n, m in masks.items()}
    save(
        output / "coverage.png",
        camera_panel(
            tiles,
            names=CAMERAS,
            title="Accumulated detected inner-corner area | 96 poses | simulation",
        ),
    )
    result = dict(
        all_images_detected=all_ok,
        images=len(frames) * 4,
        corner_coverage_percent=coverage,
    )
    write(output / "image_validation.json", result)
    if not all_ok:
        raise RuntimeError(
            "One or more rendered boards could not be detected; inspect observations.json"
        )
    return result


def live(plan, timeline, model, data, output, speed, show_coverage=False):
    from mujoco import viewer

    renderer = Renderer(model, 816, 632, 640, camera_projections=optics(plan, 816, 632))
    cv2.namedWindow("Front camera calibration", cv2.WINDOW_NORMAL)
    t = 0.0
    paused = False
    last = time.monotonic()
    captures = [s["capture"] for s in timeline["segments"] if s.get("capture")]
    projected_hulls = []
    projections = optics(plan, 816, 632)
    for row in plan.rows:
        set_pose(model, data, base_pose(row["station"]), row["q_rad"])
        projected_hulls.append(projected(data, projections))
    masks = {n: np.zeros((632, 816), np.uint8) for n in CAMERAS}
    completed = 0
    try:
        with viewer.launch_passive(model, data) as window:
            with window.lock():
                window.cam.lookat[:] = [1.0, 0, 0.6]
                window.cam.distance = 3.6
                window.cam.azimuth = 70
                window.cam.elevation = -20
                overview_options(window.opt)
            while window.is_running():
                now = time.monotonic()
                t = min(
                    timeline["duration_s"], t + (0 if paused else (now - last) * speed)
                )
                last = now
                with window.lock():
                    set_pose(model, data, *sample(timeline, t))
                    data.time = t
                window.sync()
                images = {n: renderer.image(data, n) for n in CAMERAS}
                count = sum(c["capture_time_s"] <= t for c in captures)
                if count < completed:
                    for mask in masks.values():
                        mask[:] = 0
                    completed = 0
                for hulls in projected_hulls[completed:count]:
                    for name, uv in hulls.items():
                        cv2.fillConvexPoly(
                            masks[name],
                            np.rint(cv2.convexHull(uv.astype(np.float32))).astype(
                                np.int32
                            ),
                            1,
                        )
                completed = count
                if show_coverage:
                    for name in CAMERAS:
                        mask = masks[name] > 0
                        images[name][mask] = (
                            0.45 * images[name][mask] + 0.55 * np.array([55, 170, 74])
                        ).astype(np.uint8)
                panel = camera_panel(
                    images,
                    names=CAMERAS,
                    title=f"SIM | {t:.1f}/{timeline['duration_s']:.1f}s | {completed}/96 captures | Space pause / C coverage / R restart / Q close",
                )
                footer = np.full((36, 1280, 3), 32, np.uint8)
                label = "Projected corner coverage: " + " / ".join(
                    f"{100 * m.mean():.2f}%" for m in masks.values()
                )
                cv2.putText(
                    footer,
                    label,
                    (12, 24),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.6,
                    (240, 240, 240),
                    1,
                )
                panel = np.vstack([panel, footer])
                cv2.imshow(
                    "Front camera calibration", cv2.cvtColor(panel, cv2.COLOR_RGB2BGR)
                )
                key = cv2.waitKey(1) & 255
                if key in (27, ord("q")):
                    break
                if key == 32:
                    paused = not paused
                if key == ord("r"):
                    t = 0.0
                if key == ord("c"):
                    show_coverage = not show_coverage
    finally:
        renderer.close()
        cv2.destroyAllWindows()


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument(
        "--validate",
        action="store_true",
        help="render and detect all 384 native frames",
    )
    parser.add_argument("--view", action="store_true")
    parser.add_argument(
        "--coverage",
        action="store_true",
        help="overlay accumulated projected corner coverage in live preview",
    )
    parser.add_argument(
        "--speed", type=float, default=2.0, help="view playback speed only"
    )
    args = parser.parse_args(argv)
    if not np.isfinite(args.speed) or args.speed <= 0:
        parser.error("speed must be positive")
    output = args.output.resolve()
    if not output.is_relative_to(PROJECT_ROOT / "output"):
        parser.error("Use a directory below project output/")
    output.mkdir(parents=True, exist_ok=True)
    plan = load_plan()
    timeline = plan.timeline()
    spec, model, data = build(plan)
    report = validate_geometry(plan, timeline, model, data)
    write(output / "geometry_validation.json", report)
    write(output / "trajectory.json", timeline)
    write(output / "nominal.json", plan.nominal)
    save_scene(spec, model, output)
    if args.validate:
        report["image_validation"] = capture(plan, model, data, output)
        write(output / "geometry_validation.json", report)
        # Small portable validation evidence, not binary simulation assets.
        write(INPUT / "validation.json", report)
    set_pose(model, data, base_pose(plan.rows[0]["station"]), plan.rows[0]["q_rad"])
    camera = mujoco.MjvCamera()
    camera.lookat[:] = [1, 0, 0.6]
    camera.distance = 3.6
    camera.azimuth = 70
    camera.elevation = -20
    with mujoco.Renderer(model, 800, 1280) as r:
        r.update_scene(data, camera=camera, scene_option=overview_options())
        save(output / "overview.png", r.render())
    print(
        f"[sim] 96 stops / 12 stations; {report['path_samples']} path checks; output={output}",
        flush=True,
    )
    if args.view:
        live(plan, timeline, model, data, output, args.speed, args.coverage)


if __name__ == "__main__":
    main()
