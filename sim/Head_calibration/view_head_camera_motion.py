"""Replay right-arm motion with live head images and native-pixel coverage counts."""

from pathlib import Path
import sys

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

import argparse
import json
import time

import cv2
import mujoco
import numpy as np

from sim.Head_calibration.head_camera_scene import EYES, FisheyeProjection, HeadRenderer
from sim.Head_calibration.head_camera_motion import HeadMotion
from sim.Head_calibration.head_camera_coverage import COLORS, CoverageTimeline, heatmap
from sim.Head_calibration.head_camera_site_limits import DEFAULT_TRAJECTORY
from sim.Head_calibration.aligned_head_scene import (
    AlignedMotion,
    AlignedRenderer,
    DEFAULT_ALIGNED_TRAJECTORY,
)
from sim.Head_calibration.view_end_board_setup import make_camera
from sim.Head_calibration.head_extrinsic_motion import DEFAULT_EXTRINSIC_TRAJECTORY

ROOT = Path(__file__).resolve().parent
PANEL_W = 480
PANEL_H = round(PANEL_W * 1264 / 1632)
WINDOW = "Fixed head cameras | Right arm | Coverage"


def dashboard(
    frames,
    timeline,
    elapsed,
    duration,
    phase,
    speed,
    paused,
    layer="board",
    aligned=False,
    extrinsic=False,
):
    top, label, footer = 40, 24, 44
    height = top + 2 * (label + PANEL_H) + footer
    canvas = np.full((height, PANEL_W * 2, 3), (24, 31, 40), np.uint8)
    purpose = "HEAD EXTRINSIC | RIGHT ARM" if extrinsic else "RIGHT ARM ONLY"
    text = f"{purpose} | {phase} | {elapsed:.1f}/{duration:.1f} s | {speed:g}x" + (
        " | PAUSED" if paused else ""
    )
    cv2.putText(
        canvas,
        text,
        (12, 25),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.5,
        (231, 237, 242),
        1,
        cv2.LINE_AA,
    )
    for column, eye in enumerate(EYES):
        x = column * PANEL_W
        cv2.putText(
            canvas,
            f"{eye.upper()} HEAD | "
            + (
                "aligned sim; gray = unverified region"
                if aligned
                else "live simulation"
            ),
            (x + 10, top + 17),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.46,
            (231, 237, 242),
            1,
            cv2.LINE_AA,
        )
        y = top + label
        canvas[y : y + PANEL_H, x : x + PANEL_W] = cv2.resize(
            frames[eye], (PANEL_W, PANEL_H), interpolation=cv2.INTER_AREA
        )
        y += PANEL_H
        coverage = float((timeline.counts[eye] > 0).mean())
        corner_coverage = float((timeline.corner_counts[eye] > 0).mean())
        title = (
            f"CORNERS {corner_coverage:.2%} | BOARD {coverage:.2%}"
            if aligned
            else f"BOARD {coverage:.2%} | CORNERS {corner_coverage:.2%}"
        ) + f" | {timeline.completed}/{len(timeline.captures)}"
        cv2.putText(
            canvas,
            title,
            (x + 10, y + 17),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.46,
            (231, 237, 242),
            1,
            cv2.LINE_AA,
        )
        y += label
        canvas[y : y + PANEL_H, x : x + PANEL_W] = cv2.resize(
            heatmap(
                timeline.counts[eye]
                if layer == "board"
                else timeline.corner_counts[eye]
            ),
            (PANEL_W, PANEL_H),
            interpolation=cv2.INTER_NEAREST,
        )
    y = height - footer
    cv2.putText(
        canvas,
        "Observations:",
        (10, y + 17),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.4,
        (220, 228, 235),
        1,
        cv2.LINE_AA,
    )
    for i, (color, caption) in enumerate(zip(COLORS, ("0", "1", "2", "3", "4+"))):
        x = 105 + i * 53
        cv2.rectangle(
            canvas, (x, y + 5), (x + 18, y + 18), tuple(int(c) for c in color), -1
        )
        cv2.putText(
            canvas,
            caption,
            (x + 22, y + 17),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.4,
            (220, 228, 235),
            1,
            cv2.LINE_AA,
        )
    cv2.putText(
        canvas,
        f"Heatmap: {layer.upper()} | Statistics: 1632 x 1264",
        (414, y + 17),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.4,
        (220, 228, 235),
        1,
        cv2.LINE_AA,
    )
    cv2.putText(
        canvas,
        "Space: pause | R: restart | C: board/corners | S: save | Q: close",
        (10, height - 8),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.42,
        (220, 228, 235),
        1,
        cv2.LINE_AA,
    )
    return canvas


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--trajectory",
        type=Path,
        default=DEFAULT_EXTRINSIC_TRAJECTORY
        if DEFAULT_EXTRINSIC_TRAJECTORY.exists()
        else DEFAULT_ALIGNED_TRAJECTORY
        if DEFAULT_ALIGNED_TRAJECTORY.exists()
        else DEFAULT_TRAJECTORY,
    )
    parser.add_argument("--speed", type=float, default=1.0)
    parser.add_argument("--start-at", type=float, default=0.0)
    parser.add_argument("--paused", action="store_true")
    parser.add_argument("--coverage-layer", choices=("board", "corners"))
    parser.add_argument(
        "--snapshot",
        type=Path,
        help="Save the dashboard at --start-at and exit without GUI",
    )
    args = parser.parse_args()
    if (
        not np.isfinite(args.speed)
        or args.speed <= 0
        or not np.isfinite(args.start_at)
        or args.start_at < 0
    ):
        parser.error("Speed must be positive; start time must be nonnegative")
    raw = json.loads(args.trajectory.read_text())
    model = mujoco.MjModel.from_xml_path(
        str((args.trajectory.parent / raw["scene"]).resolve())
    )
    aligned = raw.get("format") == "sw1_right_arm_head_calibration_aligned_v1"
    motion = (AlignedMotion if aligned else HeadMotion)(args.trajectory, model)
    data = mujoco.MjData(model)
    timeline = CoverageTimeline(args.trajectory.parent, motion.plan["captures"])
    elapsed = min(args.start_at, motion.duration)
    paused = args.paused
    layer = args.coverage_layer or ("corners" if aligned else "board")
    # Preview pixels are scaled for interactive speed. Counts always use the
    # full 1632x1264 validated masks, never these preview images or transit frames.
    renderer = (
        AlignedRenderer(model, motion.profile, 816, 632, face_size=640)
        if aligned
        else HeadRenderer(model, FisheyeProjection(816, 632), face_size=640)
    )
    cached_key = cached_image = None

    def frame():
        nonlocal cached_key, cached_image
        key = (elapsed, paused, layer)
        q, _, phase = motion.sample(elapsed)
        data.qpos[:] = q
        mujoco.mj_forward(model, data)
        if key == cached_key:
            return cached_image
        timeline.update(elapsed)
        frames = {eye: renderer.render(data, eye) for eye in EYES}
        cached_image = dashboard(
            frames,
            timeline,
            elapsed,
            motion.duration,
            phase,
            args.speed,
            paused,
            layer,
            aligned,
            raw.get("calibration_task") == "head_extrinsic_only",
        )
        cached_key = key
        return cached_image

    if args.snapshot:
        try:
            image = frame()
            args.snapshot.parent.mkdir(parents=True, exist_ok=True)
            cv2.imwrite(str(args.snapshot), cv2.cvtColor(image, cv2.COLOR_RGB2BGR))
            print(f"Saved coverage dashboard: {args.snapshot.resolve()}")
        finally:
            renderer.close()
        return
    from mujoco import viewer

    keys = []
    cv2.namedWindow(WINDOW, cv2.WINDOW_NORMAL)
    cv2.resizeWindow(WINDOW, 960, 40 + 2 * (24 + PANEL_H) + 44)
    print(
        "Right arm only. Live head views with per-eye fitting coverage; Space pauses, R restarts, S saves, Q closes.",
        flush=True,
    )
    try:
        with viewer.launch_passive(model, data, key_callback=keys.append) as window:
            camera = make_camera([0.22, 0, 0.80], 2.45, 140, -15)
            window.cam.lookat[:] = camera.lookat
            window.cam.distance = camera.distance
            window.cam.azimuth = camera.azimuth
            window.cam.elevation = camera.elevation
            window.opt.geomgroup[:] = 1
            window.opt.geomgroup[4] = 0
            previous = time.monotonic()
            running = True
            while running and window.is_running():
                now = time.monotonic()
                if not paused:
                    elapsed = min(
                        motion.duration, elapsed + (now - previous) * args.speed
                    )
                previous = now
                with window.lock():
                    image = frame()
                window.sync()
                cv2.imshow(WINDOW, cv2.cvtColor(image, cv2.COLOR_RGB2BGR))
                pressed = cv2.waitKey(20)
                if pressed >= 0:
                    keys.append(pressed & 255)
                while keys:
                    key = keys.pop(0)
                    if key in (ord("q"), ord("Q"), 27, 256):
                        running = False
                    elif key == 32:
                        paused = not paused
                    elif key in (ord("r"), ord("R")):
                        elapsed = 0
                    elif key in (ord("c"), ord("C")):
                        layer = "corners" if layer == "board" else "board"
                    elif key in (ord("s"), ord("S")):
                        target = (
                            args.trajectory.parent
                            / "live_snapshots"
                            / f"coverage_{elapsed:09.2f}s.png"
                        )
                        target.parent.mkdir(exist_ok=True)
                        cv2.imwrite(str(target), cv2.cvtColor(image, cv2.COLOR_RGB2BGR))
                        print(f"Saved {target}", flush=True)
                if cv2.getWindowProperty(WINDOW, cv2.WND_PROP_VISIBLE) < 1:
                    break
    finally:
        renderer.close()
        cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
