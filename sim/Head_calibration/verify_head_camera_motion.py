"""Recheck the saved right-arm path, native images, hashes and coverage timeline."""

from pathlib import Path
import sys

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

import argparse
import json

import cv2
import mujoco
import numpy as np

from sim.Head_calibration.head_camera_scene import EYES, HEIGHT, WIDTH
from sim.Head_calibration.head_camera_motion import HeadMotion, SceneChecks
from sim.Head_calibration.head_camera_coverage import CoverageTimeline
from sim.Head_calibration.head_camera_site_limits import DEFAULT_TRAJECTORY, SITE_CONSTRAINTS, apply_site_limits
from sim.Head_calibration.plan_head_camera_motion import detect_target, digest, verify_path

ROOT = Path(__file__).resolve().parent


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--trajectory",
        type=Path,
        default=DEFAULT_TRAJECTORY,
    )
    args = parser.parse_args()
    root = args.trajectory.parent
    plan = json.loads(args.trajectory.read_text())
    model = mujoco.MjModel.from_xml_path(str(root / plan["scene"]))
    motion = HeadMotion(args.trajectory, model)
    for path, expected in plan["source_hashes"].items():
        if digest(path) != expected:
            raise ValueError(f"Scene source changed: {path}")
    checks = SceneChecks(model, mujoco.MjData(model))
    if "site_constraints" in plan:
        if plan["site_constraints"] != SITE_CONSTRAINTS:
            raise ValueError("Trajectory site constraints differ from this installation")
        apply_site_limits(checks)
    path_report = verify_path(plan["segments"], checks)
    captures = plan["captures"]
    if len({c["id"] for c in captures}) != len(captures):
        raise ValueError("Duplicate capture identifiers")
    for segment, end in zip(plan["segments"], motion.ends):
        if segment["capture"] is not None:
            np.testing.assert_allclose(
                segment["capture"]["qpos"], segment["target_qpos"]
            )
            np.testing.assert_allclose(segment["capture"]["time_s"], end)
    count = 0
    for capture in captures:
        q, _, _ = motion.sample(capture["time_s"])
        np.testing.assert_allclose(q, capture["qpos"], atol=1e-9)
        point = checks.capture(q)
        if point is None:
            raise ValueError(f"Invalid capture pose: {capture['id']}")
        for eye in EYES:
            view = capture["views"][eye]
            image = root / view["image"]
            if digest(image) != view["image_sha256"]:
                raise ValueError(f"Image changed: {image}")
            frame = cv2.cvtColor(cv2.imread(str(image)), cv2.COLOR_BGR2RGB)
            if (
                frame.shape != (HEIGHT, WIDTH, 3)
                or detect_target(frame, point["metrics"][eye]["corners"]) is None
            ):
                raise ValueError(f"Native image corner verification failed: {image}")
            count += 1
    timeline = CoverageTimeline(root, captures)
    timeline.update(motion.duration)
    statistics = {}
    for eye in EYES:
        counts = timeline.counts[eye]
        np.testing.assert_array_equal(
            counts, np.load(root / f"coverage_counts_{eye}.npy")
        )
        np.testing.assert_array_equal(
            timeline.corner_counts[eye],
            np.load(root / f"corner_coverage_counts_{eye}.npy"),
        )
        np.testing.assert_allclose(
            (timeline.corner_counts[eye] > 0).mean(),
            plan["statistics"][eye]["fit_corner_hull_union_fraction"],
        )
        pixels = int((counts > 0).sum())
        if pixels != plan["statistics"][eye]["fit_board_union_pixels"]:
            raise ValueError(f"Coverage count mismatch for {eye}")
        statistics[eye] = {
            "covered_pixels": pixels,
            "fraction": pixels / (WIDTH * HEIGHT),
        }
    timeline.update(0)
    if any(
        c.any() for c in [*timeline.counts.values(), *timeline.corner_counts.values()]
    ):
        raise ValueError("Restart did not clear coverage")
    report = {
        "passed": True,
        "joint_names": plan["joint_names"],
        "path": path_report,
        "native_images_with_88_corners": count,
        "coverage": statistics,
        "coverage_restart_checked": True,
    }
    (root / "replay_verification.json").write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
