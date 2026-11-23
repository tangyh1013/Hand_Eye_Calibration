"""Compare fixed board positions using the current optics and full robot meshes."""

import argparse
import json
from pathlib import Path

import numpy as np

from plan_calibration_motion import SceneChecks, candidates
from view_calibration_setup import build_scene


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--output",
        type=Path,
        default=Path(__file__).resolve().parent / "artifacts/board_layout_search.json",
    )
    parser.add_argument("--sample-power", type=int, default=12)
    args = parser.parse_args()
    rows = []
    for x in (0.93, 0.96, 1.0, 1.04, 1.10):
        for z in (0.76, 0.82, 0.88):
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
                    ordered = sorted(
                        pool, key=lambda p: p["projected_board_fraction"], reverse=True
                    )
                    reachable = []
                    # Check actual continuous joint-space entry/return samples for
                    # the largest candidates; a good endpoint alone is insufficient.
                    for point in ordered[:40]:
                        if checks.path(np.zeros(14), point["q"]):
                            reachable.append(point)
                        if len(reachable) == 3:
                            break
                    fractions = [p["projected_board_fraction"] for p in pool]
                    row["sides"][side] = {
                        "candidate_count": len(pool),
                        "count_over_25_percent": sum(a >= 0.25 for a in fractions),
                        "count_over_30_percent": sum(a >= 0.30 for a in fractions),
                        "best_reachable_board_fraction": max(
                            (p["projected_board_fraction"] for p in reachable),
                            default=0.0,
                        ),
                        "best_qpos": reachable[0]["q"].tolist() if reachable else None,
                    }
            row["score"] = min(
                (s["best_reachable_board_fraction"] for s in row["sides"].values()),
                default=0.0,
            )
            rows.append(row)
            print(json.dumps(row), flush=True)
    rows.sort(key=lambda r: r["score"], reverse=True)
    report = {
        "simulation_only": True,
        "projection": "unchanged nominal FOV",
        "score": "minimum of left/right best reachable projected board area",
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
