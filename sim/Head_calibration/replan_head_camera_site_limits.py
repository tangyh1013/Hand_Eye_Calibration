"""Reuse verified images, omit constrained poses and recheck every connection."""

from pathlib import Path
import sys

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

import argparse
from copy import deepcopy
import json
import shutil

import numpy as np

from sim.Head_calibration.head_camera_motion import HeadMotion, SceneChecks, move_duration
from sim.Head_calibration.head_camera_scene import build_scene
from sim.Head_calibration.head_camera_site_limits import (
    DEFAULT_TRAJECTORY, RIGHT_J6_UPPER_RAD, SITE_CONSTRAINTS, apply_site_limits,
)
from sim.Head_calibration.plan_head_camera_motion import digest, verify_path

ROOT = Path(__file__).resolve().parent


def replan(source, output):
    source, output = Path(source).resolve(), Path(output).resolve()
    _, model, data = build_scene()
    motion = HeadMotion(source, model)
    plan = deepcopy(motion.plan)
    checks = SceneChecks(model, data)
    apply_site_limits(checks)
    segments, captures, removed = [], [], []
    current = np.zeros(7)
    clock = 0.0
    for raw in motion.segments:
        target = np.asarray(raw["target_qpos"])
        if target[5] > RIGHT_J6_UPPER_RAD:
            if raw["capture"]:
                removed.append(raw["capture"]["id"])
            continue
        if raw["capture"] and checks.capture(target) is None:
            raise RuntimeError(f"Capture no longer valid: {raw['capture']['id']}")
        path = [current.copy(), target.copy()] if checks.path(current, target) else checks.connect(current, target, iterations=3000)
        if path is None:
            raise RuntimeError("No collision-checked connection under the J6 planning cap")
        for index, q in enumerate(path[1:]):
            capture = deepcopy(raw["capture"]) if index == len(path) - 2 else None
            move_s = move_duration(current, q)
            hold_s = 2.0 if capture else 0.1
            if capture:
                capture.update(index=len(captures) + 1, time_s=clock + move_s + hold_s)
                captures.append(capture)
            segments.append({
                "start_s": clock, "move_s": move_s, "hold_s": hold_s,
                "target_qpos": q.tolist(), "capture": capture,
            })
            current = q.copy()
            clock += move_s + hold_s
    verification = verify_path(segments, checks)
    if len(captures) <= 30:
        raise RuntimeError("Insufficient captures after applying the planning cap")
    plan.update(
        segments=segments, captures=captures, total_duration_s=clock,
        verification=verification, site_constraints=SITE_CONSTRAINTS,
        derived_from={"path": str(source), "sha256": digest(source)},
        generation={
            "method": "retain validated captures below site cap and recheck all connections",
            "fit_count": sum(c["use"] == "fit" for c in captures),
            "validation_count": sum(c["use"] == "validation" for c in captures),
            "removed_capture_ids": removed,
            "global_optimum_proven": False,
            "new_hardware_validation": False,
        },
    )
    output.mkdir(parents=True, exist_ok=False)
    shutil.copy2(source.parent / plan["scene"], output / plan["scene"])
    for capture in captures:
        for view in capture["views"].values():
            for kind in ("image", "mask"):
                original = source.parent / view[kind]
                if digest(original) != view[kind + "_sha256"]:
                    raise ValueError(f"Source capture changed: {original}")
                destination = output / view[kind]
                destination.parent.mkdir(parents=True, exist_ok=True)
                shutil.copy2(original, destination)
    from sim.Head_calibration.head_camera_coverage import save_report

    save_report(output, plan, model, data)
    for capture in plan["captures"]:
        (output / "captures" / (capture["id"] + ".json")).write_text(json.dumps(capture, indent=2) + "\n")
    print(json.dumps({
        "captures": len(captures), "removed_ids": removed,
        "path_samples": verification["sample_count"],
        "duration_s": clock,
        "max_j6_deg": float(np.rad2deg(max(s["target_qpos"][5] for s in segments))),
    }, indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, default=ROOT.parents[1] / "output/sim/Head_calibration/artifacts/head_right_motion/trajectory.json")
    parser.add_argument("--output", type=Path, default=DEFAULT_TRAJECTORY.parent)
    args = parser.parse_args()
    replan(args.source, args.output)
