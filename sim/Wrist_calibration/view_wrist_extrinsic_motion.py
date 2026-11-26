"""Replay wrist extrinsic collection with live wrist views and fit-only coverage."""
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

from real.common.image_coverage import color_coverage
from sim.Wrist_calibration.calibration_motion import CalibrationMotion
from sim.Wrist_calibration.wrist_camera_preview import WristRenderer
from sim.Wrist_calibration.wrist_extrinsic_motion import DEFAULT_TRAJECTORY, WIDTH, HEIGHT, build_scene
from sim.Wrist_calibration.view_calibration_setup import URDF, POSE_CONFIG, overview_camera


class CaptureCoverage:
    """Count saved fit views at their stops; seeking backward rebuilds the counts."""
    def __init__(self, plan):
        self.captures = [(s["side"], s["capture"]) for s in plan["segments"]
                         if s["capture"] and s["capture"]["use"] == "fit"]
        self.reset()

    def reset(self):
        self.index = 0
        self.counts = {side: np.zeros((HEIGHT, WIDTH), np.uint16) for side in ("left", "right")}
        self.stops = dict(left=0, right=0)

    def update(self, elapsed):
        if self.index and self.captures[self.index - 1][1]["time_s"] > elapsed:
            self.reset()
        while self.index < len(self.captures) and self.captures[self.index][1]["time_s"] <= elapsed:
            side, capture = self.captures[self.index]
            points = np.rint(capture["detected_corners_px"]).astype(np.int32)
            mask = np.zeros((HEIGHT, WIDTH), np.uint8)
            cv2.fillConvexPoly(mask, cv2.convexHull(points), 1)
            self.counts[side] += mask
            self.stops[side] += 1
            self.index += 1

    def panel(self, frames, status):
        width, height = 640, 496
        panel = np.full((2 * height + 145, 2 * width, 3), 30, np.uint8)
        for i, side in enumerate(("left", "right")):
            x = i * width
            panel[42:42 + height, x:x + width] = cv2.resize(frames[side], (width, height))
            counts = self.counts[side]
            heatmap = cv2.cvtColor(color_coverage(counts), cv2.COLOR_BGR2RGB)
            panel[height + 84:2 * height + 84, x:x + width] = cv2.resize(heatmap, (width, height), interpolation=cv2.INTER_NEAREST)
            for text, y in ((f"{side.upper()} WRIST | SIMULATION", 28),
                            (f"FIT {self.stops[side]}/40 | CORNER HULL {np.mean(counts > 0) * 100:.1f}%", height + 71)):
                cv2.putText(panel, text, (x + 12, y), cv2.FONT_HERSHEY_SIMPLEX, .65, (230, 230, 230), 1)
        cv2.putText(panel, status, (12, 2 * height + 108), cv2.FONT_HERSHEY_SIMPLEX, .55, (230, 230, 230), 1)
        cv2.putText(panel, "Native grid: 1632x1264 | gray 0 / red 1 / orange 2 / yellow 3 / green 4+ fit views", (12, 2 * height + 133), cv2.FONT_HERSHEY_SIMPLEX, .53, (230, 230, 230), 1)
        return panel


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--plan", type=Path, default=DEFAULT_TRAJECTORY)
    parser.add_argument("--speed", type=float, default=1)
    parser.add_argument("--start-at", type=float, default=0)
    parser.add_argument("--paused", action="store_true")
    parser.add_argument("--snapshot", type=Path, help="write a native pair, world overview and coverage panel, then exit")
    args = parser.parse_args(argv)
    if not np.isfinite([args.speed, args.start_at]).all() or args.speed <= 0 or args.start_at < 0:
        parser.error("speed must be positive; start-at must be nonnegative")
    source = json.loads(args.plan.read_text())
    if source.get("calibration_task") != "wrist_extrinsic_only":
        parser.error("Use the dedicated wrist extrinsic plan")
    _, model, data = build_scene(source["board"]["center_base_m"])
    motion = CalibrationMotion(args.plan, model, URDF, POSE_CONFIG)
    coverage = CaptureCoverage(motion.plan)
    overview = overview_camera(source["board"]["center_base_m"])
    # Live previews are half resolution; statistics always use the native grid.
    scale = 1 if args.snapshot else 2
    renderer = WristRenderer(model, WIDTH // scale, HEIGHT // scale, face_size=1280 // scale)

    def frame(elapsed):
        data.qpos[:], status = motion.sample(elapsed)
        mujoco.mj_forward(model, data)
        frames = renderer.render(data)
        coverage.update(elapsed)
        return frames, coverage.panel(frames, status)

    try:
        if args.snapshot:
            from PIL import Image
            args.snapshot.mkdir(parents=True, exist_ok=False)
            frames, panel = frame(args.start_at)
            for side, rgb in frames.items():
                Image.fromarray(rgb).save(args.snapshot / f"{side}.png")
            Image.fromarray(panel).save(args.snapshot / "preview.png")
            with mujoco.Renderer(model, width=1500, height=1000) as scene:
                options = mujoco.MjvOption()
                options.geomgroup[3] = 1
                options.sitegroup[4] = 1
                scene.update_scene(data, camera=overview, scene_option=options)
                Image.fromarray(scene.render()).save(args.snapshot / "overview.png")
            print(args.snapshot.resolve())
            return
        import mujoco.viewer as viewer_module
        title = "Wrist extrinsic collection - live cameras and coverage"
        with viewer_module.launch_passive(model, data, show_left_ui=False, show_right_ui=False) as viewer:
            with viewer.lock():
                viewer.opt.geomgroup[3] = 1
                viewer.opt.sitegroup[4] = 1
                viewer.cam.lookat[:] = overview.lookat
                viewer.cam.distance = overview.distance
                viewer.cam.azimuth = overview.azimuth
                viewer.cam.elevation = overview.elevation
            cv2.namedWindow(title, cv2.WINDOW_NORMAL)
            cv2.resizeWindow(title, 1152, 1023)
            elapsed, paused, previous = args.start_at, args.paused, time.monotonic()
            while viewer.is_running():
                now = time.monotonic()
                if not paused:
                    elapsed = min(motion.duration, elapsed + (now - previous) * args.speed)
                previous = now
                with viewer.lock():
                    _, panel = frame(elapsed)
                cv2.imshow(title, cv2.cvtColor(panel, cv2.COLOR_RGB2BGR))
                key = cv2.waitKey(1) & 255
                if key == ord(" "):
                    paused = not paused
                elif key == ord("r"):
                    elapsed, paused = 0, False
                elif key in (27, ord("q")) or cv2.getWindowProperty(title, cv2.WND_PROP_VISIBLE) < 1:
                    break
                viewer.sync()
                time.sleep(max(0, 1 / 15 - (time.monotonic() - now)))
    finally:
        renderer.close()
        if not args.snapshot:
            cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
