"""Compare recorded and simulated corner coverage with one native-pixel metric."""

from pathlib import Path
import sys

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

import argparse
import json

import cv2
import numpy as np

from sim.Head_calibration.aligned_head_scene import (
    DEFAULT_ALIGNED_TRAJECTORY,
    CameraProjection,
    read_profile,
)
from sim.Head_calibration.head_camera_coverage import heatmap
from sim.Head_calibration.head_camera_scene import EYES, WIDTH, HEIGHT
from sim.Head_calibration.head_camera_site_limits import DEFAULT_TRAJECTORY
from sim.Head_calibration.plan_head_camera_motion import digest

ROOT = Path(__file__).resolve().parent


def observed_counts(rows, eye):
    counts = np.zeros((HEIGHT, WIDTH), np.uint16)
    accepted = 0
    for row in rows:
        if row["eye"] != eye or row["use"] != "fit" or not row["detected"]:
            continue
        corners = np.asarray(row["corners_xy_px"], dtype=np.float32)
        mask = np.zeros((HEIGHT, WIDTH), np.uint8)
        cv2.fillConvexPoly(mask, cv2.convexHull(corners).round().astype(np.int32), 1)
        counts += mask
        accepted += 1
    return counts, accepted


def main():
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--trajectory", type=Path, default=DEFAULT_ALIGNED_TRAJECTORY)
    parser.add_argument("--old-trajectory", type=Path, default=DEFAULT_TRAJECTORY)
    parser.add_argument(
        "--observations",
        type=Path,
        default=ROOT.parents[1] / "output/sim/Head_calibration/artifacts/real_alignment_20261126/observations_recovered.json",
    )
    args = parser.parse_args()
    root = args.trajectory.parent
    plan = json.loads(args.trajectory.read_text())
    evidence = json.loads(args.observations.read_text())
    old = json.loads(args.old_trajectory.read_text())
    profile = read_profile(root / plan["alignment_profile"])
    if profile["source_files_sha256"] != evidence["source_files_sha256"]:
        raise ValueError("The real evidence does not match the fitted model's dataset")
    if digest(root / plan["alignment_profile"]) != plan["alignment_profile_sha256"]:
        raise ValueError("Alignment profile changed")
    fig, axes = plt.subplots(2, 3, figsize=(15, 10.8))
    statistics = {}
    for row, eye in enumerate(EYES):
        measured, accepted = observed_counts(evidence["observations"], eye)
        previous = np.load(
            args.old_trajectory.parent / f"corner_coverage_counts_{eye}.npy"
        )
        current = np.load(root / f"corner_coverage_counts_{eye}.npy")
        projection = CameraProjection(profile, eye)
        supported = projection.mask().astype(bool)
        fractions = [float((c > 0).mean()) for c in (measured, previous, current)]
        np.testing.assert_allclose(
            fractions[1], old["statistics"][eye]["fit_corner_hull_union_fraction"]
        )
        np.testing.assert_allclose(
            fractions[2], plan["statistics"][eye]["fit_corner_hull_union_fraction"]
        )
        fit_count = sum(c["use"] == "fit" for c in plan["captures"])
        statistics[eye] = {
            "real_detected_fit_count": accepted,
            "real_fit_corner_hull_union_fraction": fractions[0],
            "old_sim_corner_hull_union_fraction": fractions[1],
            "new_sim_corner_hull_union_fraction": fractions[2],
            "new_sim_fraction_of_observed_envelope": float(
                ((current > 0) & supported).sum() / supported.sum()
            ),
            "new_sim_four_or_more_observations_fraction": float((current >= 4).mean()),
            "observed_corner_envelope_fraction": float(supported.mean()),
            "new_fit_count": fit_count,
            "new_validation_count": len(plan["captures"]) - fit_count,
        }
        titles = [
            f"REAL / ROI re-detection | {accepted} fit images",
            f"OLD SIM / nominal model | {old['generation']['fit_count']} fit images",
            f"NEW SIM / real-aligned model | {fit_count} fit images",
        ]
        for column, counts in enumerate((measured, previous, current)):
            ax = axes[row, column]
            ax.imshow(heatmap(counts))
            if column == 2:
                polygon = np.vstack([projection.polygon, projection.polygon[0]])
                ax.plot(polygon[:, 0], polygon[:, 1], color="white", lw=0.7, alpha=0.75)
            ax.set_title(
                f"{eye.upper()} | {fractions[column]:.2%} of full image\n{titles[column]}",
                fontsize=10,
            )
            ax.axis("off")
    fig.suptitle(
        "Head-camera inner-corner coverage | Right arm only | Native 1632 x 1264",
        fontsize=15,
        y=0.98,
    )
    fig.text(
        0.5,
        0.055,
        "Grey 0 / Red 1 / Orange 2 / Yellow 3 / Green 4+ observations. Validation images excluded.",
        ha="center",
        fontsize=10,
    )
    fig.text(
        0.5,
        0.025,
        "New simulation is a prediction, not a new hardware result. White line: observed corner envelope, not the lens aperture.",
        ha="center",
        fontsize=10,
    )
    fig.subplots_adjust(
        left=0.02, right=0.99, bottom=0.09, top=0.89, wspace=0.08, hspace=0.24
    )
    fig.savefig(root / "coverage_comparison.png", dpi=150)
    plt.close(fig)
    report = {
        "metric": "per-eye union of detected inner-corner convex hulls / all 1632x1264 pixels; fit images only",
        "source_dataset": evidence["source_dataset"],
        "observations_sha256": digest(args.observations),
        "new_trajectory_sha256": digest(args.trajectory),
        "new_hardware_validation": False,
        "statistics": statistics,
        "combined_equal_size_images": {
            "denominator": "2 * 1632 * 1264 pixels",
            "real_corner_hull_union_fraction": float(
                np.mean(
                    [
                        s["real_fit_corner_hull_union_fraction"]
                        for s in statistics.values()
                    ]
                )
            ),
            "new_sim_corner_hull_union_fraction": float(
                np.mean(
                    [
                        s["new_sim_corner_hull_union_fraction"]
                        for s in statistics.values()
                    ]
                )
            ),
        },
    }
    (root / "coverage_comparison.json").write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
