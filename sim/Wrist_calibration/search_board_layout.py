"""Compare fixed board positions using the current optics and full robot meshes."""

from pathlib import Path
import sys

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

import argparse
import json

import numpy as np
import cv2

from sim.Wrist_calibration.plan_calibration_motion import SceneChecks, candidates
from sim.Wrist_calibration.view_calibration_setup import build_scene
from sim.Wrist_calibration.wrist_camera_preview import project_points


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--output",
        type=Path,
        default=Path(__file__).resolve().parents[2] / "output/sim/Wrist_calibration/artifacts/board_layout_search.json",
    )
    parser.add_argument("--sample-power", type=int, default=14)
    args = parser.parse_args()
    rows = []
    for x in (1.15, 1.25, 1.35):
        for z in (0.85, 0.95, 1.05):
            center = [x, 0.0, z]
            _, model, data = build_scene(movable_arms=True, board_center=center)
            checks = SceneChecks(model, data)
            row = {
                "board_center_base_m": center,
                "pose2_valid": checks.pose(np.zeros(14)),
                "sides": {},
            }
            if row["pose2_valid"]:
                for side in ("left", "right"):
                    pool = candidates(model, data, checks, side, args.sample_power)
                    footprints = np.zeros((len(pool), 120, 160), dtype=np.uint8)
                    for index, point in enumerate(pool):
                        pixels = project_points(
                            checks.outline, point["position"], point["rotation"]
                        )
                        cv2.fillPoly(
                            footprints[index],
                            [(pixels / 4).round().astype(np.int32)],
                            1,
                        )
                    union = np.zeros((120, 160), dtype=np.uint8)
                    used, accepted = set(), []
                    while len(used) < len(pool) and len(accepted) < 48:
                        gains = np.count_nonzero(footprints & (1 - union), axis=(1, 2))
                        gains[list(used)] = -1
                        index = int(gains.argmax())
                        if gains[index] <= 0:
                            break
                        used.add(index)
                        if checks.path(np.zeros(14), pool[index]["q"]):
                            union |= footprints[index]
                            accepted.append(index)
                    row["sides"][side] = {
                        "candidate_count": len(pool),
                        "greedy_reachable_count": len(accepted),
                        "projected_union_estimate": float(union.mean()),
                    }
            row["score"] = min(
                (s["projected_union_estimate"] for s in row["sides"].values()),
                default=0.0,
            )
            rows.append(row)
            print(json.dumps(row), flush=True)
    rows.sort(key=lambda r: r["score"], reverse=True)
    report = {
        "simulation_only": True,
        "projection": "unchanged nominal FOV",
        "score": "minimum of left/right cumulative projected board footprint union",
        "acceptance": "search estimates only; final plan must pass actual image detection and full-resolution segmentation union >=85% separately per eye",
        "capture_distance_m_range": [0.5, 0.9],
        "hands_in_collision_checks": True,
        "minimum_robot_board_clearance_m": 0.02,
        "samples_per_arm_per_layout": 2**args.sample_power,
        "layouts": rows,
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2) + "\n")
    print("BEST", json.dumps(rows[0]), flush=True)


if __name__ == "__main__":
    main()
