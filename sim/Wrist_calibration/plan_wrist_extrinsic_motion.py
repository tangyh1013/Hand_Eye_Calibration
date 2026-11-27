"""Generate two sequential wrist extrinsic capture paths and native image evidence."""

from pathlib import Path
import sys
if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

import argparse
import json

import cv2
import mujoco
import numpy as np

from real.common.motion import digest
from sim.Head_calibration.head_extrinsic_motion import motion_excitation, pose_features
from sim.Head_calibration.head_camera_coverage import heatmap
from sim.Head_calibration.plan_head_camera_motion import scene_xml
from sim.Wrist_calibration.wrist_extrinsic_motion import (
    ROOT, OUTPUT_ROOT, WIDTH, HEIGHT, DEFAULT_TRAJECTORY, RULES, WristExtrinsicChecks, build_scene, transform,
)
from sim.Wrist_calibration.plan_calibration_motion import move_duration
from sim.Wrist_calibration.wrist_camera_preview import WristRenderer
from sim.Wrist_calibration.camera_geometry import camera_assumptions
from sim.Wrist_calibration.coverage_metrics import coverage_history
from sim.Wrist_calibration.view_calibration_setup import URDF, POSE_CONFIG, overview_camera


def detect(frame, expected):
    lo = np.maximum(np.floor(expected.min(0) - 40).astype(int), 0)
    hi = np.minimum(np.ceil(expected.max(0) + 41).astype(int), [WIDTH, HEIGHT])
    gray = cv2.cvtColor(frame, cv2.COLOR_RGB2GRAY)
    found, corners = cv2.findChessboardCornersSB(gray[lo[1]:hi[1], lo[0]:hi[0]], (11, 8), flags=cv2.CALIB_CB_NORMALIZE_IMAGE)
    if not found:
        return None
    corners = corners.reshape(-1, 2) + lo
    distances = np.linalg.norm(expected[:, None] - corners[None], axis=2)
    indices = distances.argmin(1)
    if len(set(indices)) != 88 or distances.min(1).max() > 2:
        return None
    return corners[indices], float(distances.min(1).max())


def select(pool, side, checks, renderer, output, fit_count, validation_count):
    if len(pool) < fit_count + validation_count:
        raise RuntimeError(f"{side}: insufficient feasible poses")
    features = pose_features(pool)
    used = np.zeros(len(pool), bool)
    nearest = np.full(len(pool), np.inf)
    accepted = []
    rejects = 0
    while len(accepted) < fit_count + validation_count:
        score = nearest.copy() if accepted else -np.linalg.norm(features - features.mean(0), axis=1)
        score[used] = -np.inf
        if not np.isfinite(score).any():
            raise RuntimeError(f"{side}: candidate poses exhausted")
        index = int(score.argmax())
        used[index] = True
        p = pool[index]
        if checks.capture(p["q"], side) is None or not checks.path(np.zeros(14), p["q"]):
            rejects += 1
            continue
        # path() ends at this capture pose.
        frame = renderer.render_camera(checks.data, side)
        detection = detect(frame, p["corners"])
        if detection is None:
            rejects += 1
            continue
        corners, error = detection
        mask = renderer.render_board_mask(checks.data, side)
        number = len(accepted) + 1
        image = output / "captures" / side / f"{number:03}.png"
        mask_path = output / "masks" / side / f"{number:03}.png"
        image.parent.mkdir(parents=True, exist_ok=True)
        mask_path.parent.mkdir(parents=True, exist_ok=True)
        if not cv2.imwrite(str(image), cv2.cvtColor(frame, cv2.COLOR_RGB2BGR)) or not cv2.imwrite(str(mask_path), mask * 255):
            raise OSError("Failed to write simulated image/mask")
        gripper_frame = f"arm_link7_{side[0]}"
        wrist = transform(checks.data, gripper_frame)
        record = {
            "id": f"{side}_{number:03}", "index": number,
            "use": "fit" if number <= fit_count else "validation",
            "image_size": [WIDTH, HEIGHT], "image_path": str(image.relative_to(OUTPUT_ROOT)),
            "image_sha256": digest(image), "board_mask_path": str(mask_path.relative_to(OUTPUT_ROOT)),
            "board_mask_sha256": digest(mask_path), "board_pixel_fraction": float(mask.mean()),
            "gripper_frame": gripper_frame,
            "T_base_gripper_planned": wrist.tolist(),
            "T_body_face_gripper": np.linalg.solve(transform(checks.data, "body_face"), wrist).tolist(),
            "T_base_optical_nominal": np.block([[p["rotation"], p["position"][:, None]], [np.zeros((1, 3)), np.ones((1, 1))]]).tolist(),
            "position": p["position"].tolist(), "rotation": p["rotation"].tolist(),
            "predicted_corners_px": p["corners"].tolist(), "detected_corners_px": corners.tolist(),
            "min_spacing": p["min_spacing"], "max_corner_error_px": error,
            "robot_board_clearance_lower_bound_m": checks.board_clearance(), **p["metrics"],
        }
        accepted.append((p["q"], record))
        nearest = np.minimum(nearest, np.linalg.norm(features - features[index], axis=1))
        print(f"[{side}] {number}/{fit_count + validation_count}; rejected {rejects}", flush=True)
    return accepted


def route(selected, side, checks, clock):
    current = np.zeros(14)
    segments = []
    capture_index = 0

    def append(target, capture):
        nonlocal clock, current, capture_index
        move = move_duration(current, target)
        hold = 2.0 if capture else 0.3
        if capture:
            capture_index += 1
            capture.update(index=capture_index, time_s=clock + move + hold)
        segments.append(dict(start_s=clock, end_s=clock + move + hold, move_s=move,
                             hold_s=hold, side=side, target_qpos=target.tolist(), capture=capture))
        clock += move + hold
        current = target.copy()

    for use in ("fit", "validation"):
        remaining = [v for v in selected if v[1]["use"] == use]
        while remaining:
            order = sorted(range(len(remaining)), key=lambda i: move_duration(current, remaining[i][0]))
            chosen = next((i for i in order if checks.path(current, remaining[i][0])), None)
            via_pose2 = chosen is None
            if via_pose2:
                if not checks.path(current, np.zeros(14)):
                    raise RuntimeError("Invalid return to pose2")
                append(np.zeros(14), None)
                chosen = order[0]
            target, capture = remaining.pop(chosen)
            if not checks.path(current, target):
                raise RuntimeError("Invalid capture transition")
            capture["via_pose2"] = via_pose2
            append(target, capture)
    if not checks.path(current, np.zeros(14)):
        raise RuntimeError("Invalid final return")
    append(np.zeros(14), None)
    return segments, clock


def verify(plan, checks, images=True):
    origin = np.zeros(14)
    fixed = {name: transform(checks.data, name) for name in ("body_face", "calibration_board")}
    count = native = 0
    diagnostics = {}
    for segment in plan["segments"]:
        target = np.array(segment["target_qpos"])
        n = max(2, int(np.ceil(np.abs(target - origin).max() / 0.015)) + 1)
        for u in np.linspace(0, 1, n):
            if not checks.pose(origin + u * (target - origin)):
                raise ValueError(f"Wrist extrinsic path failed at sample {count}")
            for name, T in fixed.items():
                np.testing.assert_allclose(transform(checks.data, name), T, atol=1e-10)
            count += 1
        capture = segment["capture"]
        if capture:
            if segment["hold_s"] != 2:
                raise ValueError("Capture must hold two seconds")
            point = checks.capture(target, segment["side"])
            if point is None:
                raise ValueError("Invalid wrist capture quality")
            actual = np.linalg.solve(transform(checks.data, "body_face"), transform(checks.data, capture["gripper_frame"]))
            np.testing.assert_allclose(actual, capture["T_body_face_gripper"], atol=1e-10)
            if images:
                path = OUTPUT_ROOT / capture["image_path"]
                if digest(path) != capture["image_sha256"]:
                    raise ValueError("Simulated image changed")
                frame = cv2.cvtColor(cv2.imread(str(path)), cv2.COLOR_BGR2RGB)
                if frame.shape != (HEIGHT, WIDTH, 3) or detect(frame, point["corners"]) is None:
                    raise ValueError("Native wrist image lacks 88 matching corners")
                native += 1
        origin = target
    np.testing.assert_array_equal(origin, np.zeros(14))
    for side in ("left", "right"):
        poses = [s["capture"]["T_body_face_gripper"] for s in plan["segments"] if s["side"] == side and s["capture"] and s["capture"]["use"] == "fit"]
        diagnostics[side] = motion_excitation(poses)
        if not diagnostics[side]["multi_axis_excitation_passed"]:
            raise ValueError(f"{side}: insufficient pose excitation")
    return {"passed": True, "path_samples": count, "native_images_with_88_corners": native,
            "excitation": diagnostics, "continuous_collision_proof": False, "hardware_validated": False}


def reports(output, plan):
    from PIL import Image
    statistics = {}
    panels = []
    for side in ("left", "right"):
        captures = [s["capture"] for s in plan["segments"] if s["side"] == side and s["capture"]]
        union, counts, _ = coverage_history(plan, side)
        corner_counts = np.zeros((HEIGHT, WIDTH), np.uint16)
        for c in captures:
            if c["use"] == "fit":
                hull = cv2.convexHull(np.rint(c["detected_corners_px"]).astype(np.int32))
                mask = np.zeros((HEIGHT, WIDTH), np.uint8)
                cv2.fillConvexPoly(mask, hull, 1)
                corner_counts += mask
        np.save(output / f"corner_counts_{side}.npy", corner_counts)
        np.save(output / f"board_counts_{side}.npy", counts)
        Image.fromarray(heatmap(corner_counts)).save(output / f"corner_coverage_{side}.png")
        panels.append(heatmap(corner_counts))
        statistics[side] = {
            "capture_count": len(captures), "fit_count": sum(c["use"] == "fit" for c in captures),
            "validation_count": sum(c["use"] == "validation" for c in captures),
            "fit_board_mask_union_fraction": float(union.mean()),
            "fit_corner_hull_union_fraction": float((corner_counts > 0).mean()),
            "minimum_corner_spacing_px": min(c["min_spacing"] for c in captures),
            "camera_to_board_center_m_range": [min(c["camera_to_board_center_m"] for c in captures), max(c["camera_to_board_center_m"] for c in captures)],
        }
    Image.fromarray(np.hstack(panels)).save(output / "coverage_both.png")
    plan["statistics"] = statistics
    (output / "trajectory.json").write_text(json.dumps(plan, indent=2) + "\n")
    (output / "validation_report.json").write_text(json.dumps(plan["verification"], indent=2) + "\n")
    (output / "report.md").write_text(
        "# Wrist extrinsic-only data collection\n\n"
        + f"1632x1264; 40 fit + 8 holdout per side; duration {plan['total_duration_s']:.2f} s.\n"
        + "Left arm then right arm; inactive arm stays at pose2. Each capture: 2 s stable dwell, select after 1 s. Right J6 <=22 degrees.\n"
        + "Camera mounting and FOV are nominal planning assumptions; formal K/D will be supplied later for offline solving.\n"
        + "Unknowns: T_gripper_camera for each wrist, and the fixed T_body_face_board. No waist encoder data is needed in this frame.\n"
        + "The fixed board is Q12-800-60, 800x600 mm, 11x8 inner corners at 60 mm; centre base_link [1.25,0,0.95] m.\n"
        + "Hands remain in collision checks and are hidden optically under the user's unobstructed-camera assumption.\n"
        + "Coverage is diagnostic; the objective is clear corners and multi-axis pose diversity, not 85% frame coverage.\n\n"
        + json.dumps(statistics, indent=2) + "\n"
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, default=OUTPUT_ROOT / "artifacts/calibration_motion/trajectory.json")
    parser.add_argument("--output", type=Path, default=DEFAULT_TRAJECTORY.parent)
    args = parser.parse_args()
    source = json.loads(args.source.read_text())
    if source["source_urdf_sha256"] != digest(URDF) or source["pose_config_sha256"] != digest(POSE_CONFIG):
        raise ValueError("Proposal model changed")
    output = args.output.resolve()
    output.relative_to(OUTPUT_ROOT)
    output.mkdir(parents=True, exist_ok=False)
    spec, model, data = build_scene(source["board"]["center_base_m"])
    checks = WristExtrinsicChecks(model, data)
    renderer = WristRenderer(model, WIDTH, HEIGHT, face_size=1280)
    segments = []
    counts = {}
    clock = 0.0
    try:
        for side in ("left", "right"):
            raw = np.load(args.source.parent / f"candidates_{side}.npz", allow_pickle=False)["q"]
            pool = [p for q in raw if (p := checks.capture(q, side, full=False)) is not None]
            counts[side] = len(pool)
            print(f"[{side}] {len(pool)} quality candidates", flush=True)
            selected = select(pool, side, checks, renderer, output, 40, 8)
            additions, clock = route(selected, side, checks, clock)
            segments.extend(additions)
    finally:
        renderer.close()
    scene = output / "scene.xml"
    scene.write_text(scene_xml(spec))
    sources = [Path(__file__).resolve(), ROOT / "wrist_extrinsic_motion.py", ROOT / "camera_geometry.py", ROOT / "wrist_camera_preview.py",
               ROOT / "view_calibration_setup.py", ROOT / "plan_calibration_motion.py", ROOT / "coverage_metrics.py",
               ROOT.parent / "common/robot_model.py", ROOT.parent / "common/cubemap.py",
               ROOT.parent / "Head_calibration/head_extrinsic_motion.py"]
    plan = {k: v for k, v in source.items() if k not in ("segments", "statistics", "generation")}
    plan.update(calibration_task="wrist_extrinsic_only", camera_assumptions=camera_assumptions(WIDTH, HEIGHT),
                scene="scene.xml", scene_sha256=digest(scene), source_hashes={str(p): digest(p) for p in sources},
                segments=segments, total_duration_s=clock,
                generation={"objective": "clear native corners and max-min SE3 diversity", "planning_rules": RULES, "quality_candidates": counts},
                offline_calibration={"solve_during_capture": False, "formal_intrinsics_status": "to_be_supplied_later",
                    "reference_frame": "body_face", "equation": "T_body_face_gripper_i @ T_gripper_camera @ T_camera_board_i = T_body_face_board"})
    reopened = mujoco.MjModel.from_xml_path(str(scene))
    d = mujoco.MjData(reopened)
    mujoco.mj_forward(reopened, d)
    plan["verification"] = verify(plan, WristExtrinsicChecks(reopened, d))
    reports(output, plan)
    data.qpos[:] = next(s["target_qpos"] for s in segments if s["capture"])
    mujoco.mj_forward(model, data)
    from PIL import Image
    with mujoco.Renderer(model, width=1500, height=1000) as r:
        r.update_scene(data, camera=overview_camera(checks.center))
        Image.fromarray(r.render()).save(output / "trajectory_overview.png")
    print(json.dumps({"output": str(output), "duration_s": clock, "statistics": plan["statistics"], "verification": plan["verification"]}, indent=2), flush=True)


if __name__ == "__main__":
    main()
