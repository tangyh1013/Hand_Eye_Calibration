"""Plot left/right cumulative board coverage from saved segmentation masks."""

from pathlib import Path
import sys

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

import argparse
import json

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.font_manager import FontProperties
import numpy as np

from sim.Wrist_calibration.coverage_metrics import coverage_history, coverage_report, TARGET


def plot(plan_path, output=None):
    plan = json.loads(plan_path.read_text())
    output = output or plan_path.parent
    output.mkdir(parents=True, exist_ok=True)
    font = FontProperties(
        fname="/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc"
    )
    fig, axes = plt.subplots(
        2, 2, figsize=(12.8, 9.3), gridspec_kw={"height_ratios": [3, 1]}
    )
    report = coverage_report(plan)
    for column, side in enumerate(("left", "right")):
        union, _, history = coverage_history(plan, side)
        info = report["sides"][side]
        pixels = np.zeros((*union.shape, 3), dtype=np.uint8)
        pixels[:] = [44, 52, 65]
        pixels[union] = [59, 187, 155]
        axes[0, column].imshow(pixels)
        label = "左腕" if side == "left" else "右腕"
        axes[0, column].set_title(
            f"{label}：累计覆盖 {info['fit_union_fraction']:.2%}  /  目标 85%\n"
            f"{len(history)} 张拟合图片，{info['fit_covered_pixels']:,} / 307,200 像素",
            fontproperties=font,
            fontsize=13,
        )
        axes[0, column].set_xlim(-0.5, 639.5)
        axes[0, column].set_ylim(479.5, -0.5)
        axes[1, column].plot(
            np.arange(1, len(history) + 1),
            [h["fraction"] * 100 for h in history],
            color="#159d7f",
            linewidth=2,
        )
        axes[1, column].axhline(TARGET * 100, color="#d36c35", linestyle="--")
        axes[1, column].set_ylim(0, 100)
        axes[1, column].set_xlabel("已采集的拟合图片数量", fontproperties=font)
        axes[1, column].set_ylabel("累计覆盖率 (%)", fontproperties=font)
        axes[1, column].grid(alpha=0.2)
    center = plan["board"]["center_base_m"]
    fig.suptitle(
        f"双腕标定覆盖：每个相机分别计算像素并集\n固定板中心 base_link = {center} m；名义 FOV 仿真，包含板白边",
        fontproperties=font,
        fontsize=15,
    )
    fig.text(
        0.5,
        0.015,
        "绿色=至少一张拟合图中可见的板面（含白边）；深色=未覆盖；未裁剪或放大相机图像",
        ha="center",
        fontproperties=font,
        fontsize=11,
    )
    fig.tight_layout(rect=(0, 0.035, 1, 0.92), h_pad=4.0)
    fig.savefig(output / "cumulative_coverage.png", dpi=130)
    plt.close(fig)
    (output / "cumulative_coverage.json").write_text(
        json.dumps(report, indent=2) + "\n"
    )
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--plan",
        type=Path,
        default=Path(__file__).resolve().parents[2]
        / "output/sim/Wrist_calibration/artifacts/calibration_motion/trajectory.json",
    )
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    report = plot(args.plan, args.output)
    print(
        json.dumps(
            {
                s: {k: v for k, v in data.items() if k != "history"}
                for s, data in report["sides"].items()
            },
            indent=2,
        )
    )
