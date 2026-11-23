"""Standalone numerical report and diagnostic figures for a completed fit."""

import cv2
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


def write_report(output, results, summary):
    sides = list(results)
    fig, axes = plt.subplots(3, len(sides), figsize=(6 * len(sides), 9), squeeze=False)
    for col, side in enumerate(sides):
        records = results[side]["frames"]
        nfit = results[side]["metrics"]["fit"]["count"]
        x = np.arange(1, len(records) + 1)
        axes[0, col].plot(
            x,
            [r["pnp_rms_px"] for r in records],
            "o-",
            ms=3,
            label="Board pose reprojection",
        )
        axes[0, col].plot(
            x,
            [r["robot_projection_rms_px"] for r in records],
            "o-",
            ms=3,
            label="Robot + hand-eye prediction",
        )
        axes[0, col].legend(fontsize=8)
        axes[0, col].set(
            title=f"{side.upper()} wrist | {nfit} fit + {len(records) - nfit} validation",
            ylabel="RMS per corner (px)",
        )
        for row, key, label in (
            (1, "translation_mm", "Fixed-board displacement (mm)"),
            (2, "rotation_deg", "Fixed-board rotation error (deg)"),
        ):
            axes[row, col].plot(
                x, [r["board_consistency"][key] for r in records], ".-", color="#206a8a"
            )
            axes[row, col].set_ylabel(label)
        for ax in axes[:, col]:
            ax.axvspan(nfit + 0.5, len(records) + 0.5, color="#f5b041", alpha=0.18)
            ax.axvline(nfit + 0.5, color="#9a650e", ls="--", lw=0.8)
            ax.set(xlim=(0.5, len(records) + 0.5), ylim=(0, None))
            ax.grid(alpha=0.2)
        axes[2, col].set_xlabel("Capture order (shaded: held-out validation)")
    fig.suptitle(
        "Wrist calibration | simulation PNGs | validation frames excluded from fitting"
    )
    fig.tight_layout()
    fig.savefig(output / "error_summary.png", dpi=160)
    plt.close(fig)

    tiles = []
    for side in sides:
        record = max(
            (r for r in results[side]["frames"] if r["use"] == "validation"),
            key=lambda r: r["robot_projection_rms_px"],
        )
        image = cv2.imread(record["image_path"])
        for detected, predicted in zip(
            record["detected_corners_px"], record["robot_projected_corners_px"]
        ):
            cv2.circle(
                image,
                tuple(np.rint(detected).astype(int)),
                3,
                (60, 230, 40),
                1,
                cv2.LINE_AA,
            )
            cv2.drawMarker(
                image,
                tuple(np.rint(predicted).astype(int)),
                (230, 50, 220),
                cv2.MARKER_CROSS,
                4,
                1,
                cv2.LINE_AA,
            )
        tile = cv2.copyMakeBorder(
            image, 58, 0, 0, 0, cv2.BORDER_CONSTANT, value=(26, 32, 39)
        )
        title = f"{side.upper()} | {record['id']} | held-out RMS {record['robot_projection_rms_px']:.3f} px"
        cv2.putText(
            tile,
            title,
            (12, 22),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.56,
            (240, 240, 240),
            1,
            cv2.LINE_AA,
        )
        cv2.putText(
            tile,
            "Green: detected | Magenta: robot + calibrated hand-eye",
            (12, 46),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.45,
            (220, 220, 220),
            1,
            cv2.LINE_AA,
        )
        tiles.append(tile)
    if not cv2.imwrite(str(output / "validation_overlay.png"), np.hstack(tiles)):
        raise OSError("Could not write validation overlay")

    counts = "；".join(
        f"{side}：{r['metrics']['fit']['count']} 张拟合、{r['metrics']['validation']['count']} 张验证"
        for side, r in results.items()
    )
    lines = [
        "# 仿真腕部内参和手眼标定结果",
        "",
        f"质量检查：**{summary['status'].upper()}**。{counts}。验证图未参与参数拟合。",
        "",
        "| 相机 | 拟合内参 RMS / px | 验证 PnP RMS / px | 验证机器人预测 RMS / px | 手眼平移真值误差 / mm | 手眼旋转真值误差 / ° |",
        "| --- | ---: | ---: | ---: | ---: | ---: |",
    ]
    for side, result in results.items():
        m = result["metrics"]
        error = summary["simulation_comparison"][side]["hand_eye_error"]
        lines.append(
            f"| {side} | {m['fit']['pnp_reprojection_rms_px']:.4f} | {m['validation']['pnp_reprojection_rms_px']:.4f} | {m['validation']['robot_projection_rms_px']:.4f} | {error['translation_mm']:.4f} | {error['rotation_deg']:.4f} |"
        )
    lines += [
        "",
        "PnP RMS 允许每张验证图独立求板位姿；机器人预测 RMS 直接使用机器人位姿、固定手眼变换和拟合得到的固定板位，更能检验完整标定链路。RMS 按每个角点的二维欧氏误差计算。",
        "",
        "![误差诊断](error_summary.png)",
        "",
        "![验证图角点叠加](validation_overlay.png)",
        "",
    ]
    for side, result in results.items():
        lines += [
            f"## {side}",
            "",
            f"图像尺寸：{result['image_size_wh']}，模型：{result['camera_model']}。",
            "",
            "K（像素）：",
            "```text",
            np.array2string(np.asarray(result["K"]), precision=6),
            "```",
            "",
            f"D，顺序 {result['distortion_order']}：",
            "```text",
            np.array2string(np.asarray(result["D"]), precision=9),
            "```",
            "",
            f"T_gripper_camera（相机光学坐标 → {result['gripper_frame']}，平移单位 m）：",
            "```text",
            np.array2string(np.asarray(result["T_gripper_camera"]), precision=9),
            "```",
            "",
            f"完整数据：[相机标定结果]({side}_calibration.json)。",
            "",
        ]
    lines += [
        "## 解释与限制",
        "",
        "- 仿真安装真值和板位只在拟合完成后用于对比；没有使用预测角点作为检测结果。",
        "- 未标记棋盘格的坐标轴标签可相差 180°。报告保留原始板位误差，并单独列出等价标签下的误差；此差异不改变手眼变换。",
        "- 这些结果仅验证算法在现有仿真投影和渲染下的表现，不是真机标定参数，也不是实测精度承诺。",
        "- 真实图像需要与曝光时刻对应的实测机器人位姿；停点日志本身不含图像。",
        "- 径向模型检查只覆盖实际检测角点的角域，未覆盖画面区域的投影精度尚未验证。",
        "",
        "数值和来源：[summary.json](summary.json)、[simulation_comparison.json](simulation_comparison.json)。",
    ]
    (output / "report.md").write_text("\n".join(lines) + "\n")
