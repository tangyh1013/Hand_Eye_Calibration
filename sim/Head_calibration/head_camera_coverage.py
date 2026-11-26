"""Native-resolution target coverage shared by saved reports and the live viewer."""

import hashlib
import json
from pathlib import Path

import cv2
import mujoco
import numpy as np

from sim.Head_calibration.head_camera_scene import EYES, HEIGHT, WIDTH
from sim.Head_calibration.view_end_board_setup import make_camera

COLORS = np.array(
    [[70, 70, 70], [204, 62, 45], [239, 142, 35], [237, 209, 58], [55, 165, 71]],
    dtype=np.uint8,
)


def heatmap(counts):
    """RGB: grey=0, red=1, orange=2, yellow=3, green=4+ fitting images."""
    return COLORS[np.minimum(counts, 4)]


def read_mask(output, capture, eye):
    path = Path(output) / capture["views"][eye]["mask"]
    raw = path.read_bytes()
    expected_hash = capture["views"][eye].get("mask_sha256")
    if expected_hash and hashlib.sha256(raw).hexdigest() != expected_hash:
        raise ValueError(f"Coverage mask differs from the verified capture: {path}")
    mask = cv2.imdecode(np.frombuffer(raw, np.uint8), cv2.IMREAD_GRAYSCALE)
    if mask is None or mask.shape != (HEIGHT, WIDTH):
        raise ValueError(f"Invalid native-resolution mask: {path}")
    return mask > 0


class CoverageTimeline:
    """Seeking/restarting reconstructs counts using completed fit captures only."""

    def __init__(self, output, captures):
        self.output = Path(output)
        self.captures = [c for c in captures if c["use"] == "fit"]
        self.times = np.array([c["time_s"] for c in self.captures])
        if np.any(np.diff(self.times) <= 0):
            raise ValueError("Capture timestamps must increase")
        self.counts = {eye: np.zeros((HEIGHT, WIDTH), np.uint16) for eye in EYES}
        self.corner_counts = {eye: np.zeros((HEIGHT, WIDTH), np.uint16) for eye in EYES}
        self.completed = 0

    def update(self, elapsed):
        count = int(np.searchsorted(self.times, elapsed, side="right"))
        if count < self.completed:
            for pixels in [*self.counts.values(), *self.corner_counts.values()]:
                pixels.fill(0)
            self.completed = 0
        for capture in self.captures[self.completed : count]:
            for eye in EYES:
                self.counts[eye] += read_mask(self.output, capture, eye)
                points = np.asarray(
                    capture["views"][eye]["detection"]["detected_corners_px"]
                )
                hull = (
                    cv2.convexHull(points.astype(np.float32)).round().astype(np.int32)
                )
                mask = np.zeros((HEIGHT, WIDTH), np.uint8)
                cv2.fillConvexPoly(mask, hull, 1)
                self.corner_counts[eye] += mask
        changed = count != self.completed
        self.completed = count
        return changed


def save_report(output, plan, model, data):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from PIL import Image

    output = Path(output)
    timeline = CoverageTimeline(output, plan["captures"])
    history = {eye: [] for eye in EYES}
    for capture in timeline.captures:
        timeline.update(capture["time_s"] + 1e-8)
        capture["fit_union_after"] = {}
        for eye in EYES:
            fraction = float((timeline.counts[eye] > 0).mean())
            history[eye].append(fraction)
            capture["fit_union_after"][eye] = fraction
    statistics = {}
    for eye in EYES:
        counts = timeline.counts[eye]
        views = [c["views"][eye] for c in plan["captures"]]
        statistics[eye] = {
            "fit_board_union_fraction": float((counts > 0).mean()),
            "fit_board_union_pixels": int((counts > 0).sum()),
            "image_pixels": WIDTH * HEIGHT,
            "fit_corner_hull_union_fraction": float(
                (timeline.corner_counts[eye] > 0).mean()
            ),
            "single_board_fraction_range": [
                min(v["board_fraction"] for v in views),
                max(v["board_fraction"] for v in views),
            ],
            "distance_m_range": [
                min(v["distance_m"] for v in views),
                max(v["distance_m"] for v in views),
            ],
            "incidence_deg_range": [
                min(v["incidence_deg"] for v in views),
                max(v["incidence_deg"] for v in views),
            ],
            "min_corner_spacing_px": min(v["min_corner_spacing_px"] for v in views),
            "max_corner_verification_error_px": max(
                v["detection"]["max_error_px"] for v in views
            ),
        }
        np.save(output / f"coverage_counts_{eye}.npy", counts)
        np.save(
            output / f"corner_coverage_counts_{eye}.npy", timeline.corner_counts[eye]
        )
        Image.fromarray(heatmap(counts)).save(output / f"coverage_{eye}.png")
        Image.fromarray(heatmap(timeline.corner_counts[eye])).save(
            output / f"corner_coverage_{eye}.png"
        )
    plan["statistics"] = statistics
    (output / "trajectory.json").write_text(json.dumps(plan, indent=2) + "\n")
    report = {
        "statistics": statistics,
        "fit_count": len(timeline.captures),
        "validation_count": len(plan["captures"]) - len(timeline.captures),
        "total_duration_s": plan["total_duration_s"],
        "verification": plan["verification"],
        "coverage_definition": "Per-eye native-pixel union of visible target plate and chessboard, excluding holder and hold-out captures",
        "color_bins": {
            "grey": 0,
            "red": 1,
            "orange": 2,
            "yellow": 3,
            "green": "4 or more",
        },
    }
    (output / "validation_report.json").write_text(json.dumps(report, indent=2) + "\n")
    fig, axes = plt.subplots(
        2, 2, figsize=(13, 8), gridspec_kw={"height_ratios": [3, 1]}
    )
    for col, eye in enumerate(EYES):
        axes[0, col].imshow(heatmap(timeline.counts[eye]))
        axes[0, col].axis("off")
        axes[0, col].set_title(
            f"{eye.upper()} HEAD | {statistics[eye]['fit_board_union_fraction']:.1%} board union\n"
            f"1632 x 1264 | {len(timeline.captures)} fit captures"
        )
        axes[1, col].plot(
            np.arange(1, len(history[eye]) + 1),
            np.asarray(history[eye]) * 100,
            color="#399f49",
        )
        axes[1, col].set(
            xlabel="Completed fitting captures", ylabel="Coverage (%)", ylim=(0, 100)
        )
        axes[1, col].grid(alpha=0.2)
    fig.suptitle(
        "RIGHT ARM ONLY | Fixed head cameras | Grey 0 / Red 1 / Orange 2 / Yellow 3 / Green 4+"
    )
    fig.tight_layout()
    fig.savefig(output / "coverage_dashboard.png", dpi=160)
    plt.close(fig)
    # Save the whole robot at a representative acquisition pose.
    middle = plan["captures"][len(plan["captures"]) // 2]
    data.qpos[:] = middle["qpos"]
    mujoco.mj_forward(model, data)
    with mujoco.Renderer(model, height=1000, width=1500) as renderer:
        opt = mujoco.MjvOption()
        opt.geomgroup[:] = 1
        opt.geomgroup[4] = 0
        renderer.update_scene(
            data, camera=make_camera([0.22, 0, 0.80], 2.45, 140, -15), scene_option=opt
        )
        Image.fromarray(renderer.render()).save(output / "trajectory_overview.png")
    lines = [
        "# Right-arm head-camera calibration simulation",
        "",
        f"Fitting captures: {len(timeline.captures)}; hold-out captures: {report['validation_count']}.",
        f"Duration: {plan['total_duration_s'] / 60:.2f} min. Only seven right-arm joints move.",
        "",
        "| Head image | Plate union | Corner-hull union | Camera-to-target range |",
        "|---|---:|---:|---:|",
    ]
    for eye in EYES:
        s = statistics[eye]
        lo, hi = s["distance_m_range"]
        lines.append(
            f"| {eye} | {s['fit_board_union_fraction']:.2%} | {s['fit_corner_hull_union_fraction']:.2%} | {lo:.3f}–{hi:.3f} m |"
        )
    lines += [
        "",
        f"Path samples checked: {plan['verification']['sample_count']}.",
        "All saved images contain 88 verified corners at native resolution. Detection uses a projected ROI without resizing.",
        "Coverage excludes the grey holder and held-out captures. Search is finite; global optimality is not proven.",
        "Nominal FOV model and photo-based board mount are unmeasured. Head pupil offset is a fixed +22 mm housing-X assumption.",
        "Collision checks use convex visual geometry and sampled paths; dynamics and hardware execution are not validated.",
    ]
    (output / "report.md").write_text("\n".join(lines) + "\n")
    print("Final actual coverage:", json.dumps(statistics), flush=True)
