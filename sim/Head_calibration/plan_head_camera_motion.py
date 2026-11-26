"""Search, render and verify right-arm target poses for the fixed head cameras."""

from pathlib import Path
import sys

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

import argparse
import hashlib
import json
import xml.etree.ElementTree as ET

import cv2
import mujoco
import numpy as np
from scipy.spatial.distance import cdist
from scipy.stats import qmc

from sim.Head_calibration.head_camera_scene import (
    EYES,
    HEIGHT,
    WIDTH,
    JOINT_NAMES,
    HeadRenderer,
    build_scene,
)
from sim.Head_calibration.head_camera_motion import MAX_STEP, V_MAX, A_MAX, SceneChecks, move_duration
from sim.Head_calibration.head_camera_site_limits import DEFAULT_TRAJECTORY, SITE_CONSTRAINTS
from sim.common.robot_model import URDF, POSE_CONFIG
from sim.Head_calibration.view_end_board_setup import scene_metadata, BOARD_SIZE

ROOT = Path(__file__).resolve().parent
COARSE_SIZE = (160, 124)
BIT_COUNT = (
    np.unpackbits(np.arange(256, dtype=np.uint8)[:, None], axis=1)
    .sum(1)
    .astype(np.uint8)
)


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def scene_xml(spec):
    """Preserve kinematic poses across the default XML writer's rounding."""
    root = ET.fromstring(spec.to_xml())
    world = root.find("worldbody")
    for kind, objects in (("body", spec.bodies), ("camera", spec.cameras)):
        by_name = {obj.name: obj for obj in objects}
        for node in world.iter(kind):
            obj = by_name[node.get("name")]
            for field in ("pos", "quat"):
                node.set(field, " ".join(format(float(v), ".17g") for v in getattr(obj, field)))
    return ET.tostring(root, encoding="unicode")


def candidates(checks, power, cache=None):
    if cache:
        stored = np.load(cache, allow_pickle=False)
        if json.loads(str(stored["optics"])) != checks.projection.metadata():
            raise ValueError("Candidate cache has different optics")
        raw = stored["q"]
        searched = int(stored["samples"])
    else:
        raw = qmc.scale(
            qmc.Sobol(7, scramble=True, seed=20261125).random_base2(power),
            checks.lo,
            checks.hi,
        )
        searched = len(raw)
    pool = []
    for i, q in enumerate(raw):
        point = checks.capture(q)  # Recheck cached poses against current geometry too.
        if point is not None:
            pool.append(point)
        if not cache and (i + 1) % 131072 == 0:
            print(
                f"Candidates: {i + 1}/{len(raw)} searched, {len(pool)} feasible",
                flush=True,
            )
    print(
        f"Verified pool: {len(pool)} poses, originally {searched} samples", flush=True
    )
    return pool, searched


def pack_footprints(pool):
    packed = np.empty(
        (len(pool), len(EYES), COARSE_SIZE[0] * COARSE_SIZE[1] // 8), np.uint8
    )
    for i, point in enumerate(pool):
        for j, eye in enumerate(EYES):
            mask = np.zeros(COARSE_SIZE[::-1], np.uint8)
            poly = point["metrics"][eye]["outline"] / [WIDTH, HEIGHT] * COARSE_SIZE
            cv2.fillPoly(mask, [poly.round().astype(np.int32)], 1)
            packed[i, j] = np.packbits(mask.ravel())
    return packed


def detect_target(frame, expected):
    """Native-pixel ROI avoids detecting the stationary left board by mistake."""
    lower = np.maximum(0, np.floor(expected.min(0) - 45).astype(int))
    upper = np.minimum([WIDTH, HEIGHT], np.ceil(expected.max(0) + 46).astype(int))
    gray = cv2.cvtColor(frame, cv2.COLOR_RGB2GRAY)
    found, corners = cv2.findChessboardCornersSB(
        gray[lower[1] : upper[1], lower[0] : upper[0]],
        (11, 8),
        cv2.CALIB_CB_NORMALIZE_IMAGE,
    )
    if not found:
        return None
    corners = corners.reshape(-1, 2) + lower
    distances = cdist(expected, corners)
    nearest = distances.argmin(1)
    if len(set(nearest)) != 88 or distances.min(1).max() > 2.0:
        return None
    errors = distances[np.arange(88), nearest]
    return {
        "count": 88,
        "max_error_px": float(errors.max()),
        "rms_error_px": float(np.sqrt(np.mean(errors**2))),
        "method": "OpenCV SB on projected target ROI, native pixels, no resize",
        "detected_corners_px": corners[nearest].tolist(),
    }


def transform(data, name):
    body = data.body(name)
    result = np.eye(4)
    result[:3, :3] = body.xmat.reshape(3, 3)
    result[:3, 3] = body.xpos
    return result.tolist()


def save_capture(output, number, use, point, renderer, checks):
    # Restores the capture pose after path checking moved the simulation state.
    point = checks.capture(point["q"])
    if point is None:
        return None
    frames = {}
    masks = {}
    detections = {}
    for eye in EYES:
        frames[eye] = renderer.render(checks.data, eye)
        detection = detect_target(frames[eye], point["metrics"][eye]["corners"])
        if detection is None:
            return None
        detections[eye] = detection
        masks[eye] = renderer.render(checks.data, eye, segmentation=True).astype(bool)
    record = {
        "id": f"{number:03}",
        "use": use,
        "qpos": point["q"].tolist(),
        "T_base_wrist": transform(checks.data, "r_wrist"),
        "T_base_board_nominal": transform(checks.data, "right_calibration_board"),
        "views": {},
    }
    for eye in EYES:
        image = Path("captures") / eye / f"{number:03}.png"
        mask = Path("masks") / eye / f"{number:03}.png"
        (output / image).parent.mkdir(parents=True, exist_ok=True)
        (output / mask).parent.mkdir(parents=True, exist_ok=True)
        cv2.imwrite(
            str(output / image),
            cv2.cvtColor(frames[eye], cv2.COLOR_RGB2BGR),
            [cv2.IMWRITE_PNG_COMPRESSION, 3],
        )
        cv2.imwrite(str(output / mask), masks[eye].astype(np.uint8) * 255)
        metrics = {
            k: v
            for k, v in point["metrics"][eye].items()
            if k not in ("corners", "outline")
        }
        record["views"][eye] = {
            **metrics,
            "image": str(image),
            "mask": str(mask),
            "image_sha256": digest(output / image),
            "mask_sha256": digest(output / mask),
            "board_fraction": float(masks[eye].mean()),
            "detection": detections[eye],
        }
    (output / "captures" / f"{number:03}.json").write_text(
        json.dumps(record, indent=2) + "\n"
    )
    return record, masks


def select(
    pool,
    checks,
    renderer,
    output,
    fit_count,
    max_fit_count,
    validation_count,
    initial_records=(),
):
    if len(pool) < fit_count + validation_count:
        raise RuntimeError("Insufficient feasible candidate poses")
    footprints = pack_footprints(pool)
    pool_union = np.unpackbits(np.bitwise_or.reduce(footprints, axis=0), axis=1).mean(1)
    features = np.array(
        [np.r_[p["position"] * 4, p["rotation"].ravel() * 0.5] for p in pool]
    )
    union = {eye: np.zeros((HEIGHT, WIDTH), bool) for eye in EYES}
    selection_seen = np.zeros_like(footprints[0])
    used = np.zeros(len(pool), bool)
    indices = []
    selected = []
    rejects = {"home_path": 0, "detection": 0}
    fit = validation = 0
    if initial_records:
        from sim.Head_calibration.head_camera_coverage import read_mask

        pool_q = np.array([point["q"] for point in pool])
        for record in initial_records:
            q = np.array(record["qpos"])
            point = checks.capture(q)
            if point is None:
                raise ValueError(f"Saved capture {record['id']} fails current geometry")
            np.testing.assert_allclose(
                transform(checks.data, "right_calibration_board"),
                record["T_base_board_nominal"],
                atol=1e-9,
            )
            np.testing.assert_allclose(
                transform(checks.data, "r_wrist"),
                record["T_base_wrist"],
                atol=1e-9,
            )
            for eye in EYES:
                image = output / record["views"][eye]["image"]
                if digest(image) != record["views"][eye]["image_sha256"]:
                    raise ValueError(f"Saved capture image changed: {image}")
                frame = cv2.cvtColor(cv2.imread(str(image)), cv2.COLOR_BGR2RGB)
                if (
                    frame.shape != (HEIGHT, WIDTH, 3)
                    or detect_target(frame, point["metrics"][eye]["corners"]) is None
                ):
                    raise ValueError(
                        f"Saved image disagrees with current projection: {image}"
                    )
                mask = read_mask(output, record, eye)
                if record["use"] == "fit":
                    union[eye] |= mask
            home_path = checks.connect(np.zeros(7), q, iterations=900)
            if home_path is None:
                raise ValueError(f"Cannot reconnect saved capture {record['id']}")
            index = int(np.linalg.norm(pool_q - q, axis=1).argmin())
            np.testing.assert_allclose(pool_q[index], q, atol=1e-10)
            used[index] = True
            indices.append(index)
            if record["use"] == "fit":
                selection_seen |= footprints[index]
            selected.append({"record": record, "q": q, "home_path": home_path})
            fit += record["use"] == "fit"
            validation += record["use"] == "validation"
        print(f"Resumed {fit} fitting and {validation} held-out captures", flush=True)
    while fit < max_fit_count or validation < validation_count:
        # Rank using the same approximate geometry for candidate and accumulated
        # footprints. Mixing these polygons with actual rendered masks leaves
        # persistent frame/rounding slivers and repeatedly selects the same pose.
        # Reported coverage below always uses the native rendered masks instead.
        gain = BIT_COUNT[footprints & ~selection_seen[None]].sum((1, 2)) / (
            2 * np.prod(COARSE_SIZE)
        )
        diversity = (
            cdist(features, features[indices]).min(1)
            if indices
            else np.zeros(len(pool))
        )
        available = gain.copy()
        available[used] = -np.inf
        is_fit = fit < fit_count or (fit < max_fit_count and available.max() >= 0.0002)
        if not is_fit and validation >= validation_count:
            break
        score = gain + 0.0002 * diversity if is_fit else diversity
        score[used] = -np.inf
        if not np.isfinite(score).any():
            raise RuntimeError(
                f"Candidate pool exhausted: fit={fit}, validation={validation}, rejects={rejects}"
            )
        index = int(score.argmax())
        used[index] = True
        point = pool[index]
        home_path = checks.connect(np.zeros(7), point["q"], iterations=900)
        if home_path is None:
            rejects["home_path"] += 1
            continue
        result = save_capture(
            output,
            len(selected) + 1,
            "fit" if is_fit else "validation",
            point,
            renderer,
            checks,
        )
        if result is None:
            rejects["detection"] += 1
            continue
        record, masks = result
        selected.append({"record": record, "q": point["q"], "home_path": home_path})
        indices.append(index)
        if is_fit:
            fit += 1
            selection_seen |= footprints[index]
            for eye in EYES:
                union[eye] |= masks[eye]
        else:
            validation += 1
        print(
            f"Accepted fit {fit}, holdout {validation}; coverage "
            + " / ".join(f"{eye} {union[eye].mean():.2%}" for eye in EYES)
            + f"; rejects {rejects}",
            flush=True,
        )
    return selected, {
        "candidate_board_union_estimate": dict(zip(EYES, pool_union.tolist())),
        "selection_rejects": rejects,
        "fit_count": fit,
        "validation_count": validation,
    }


def route(selected, checks):
    current = np.zeros(7)
    current_home = [current.copy()]
    segments = []
    ordered = []
    clock = 0.0

    def add_path(path, capture):
        nonlocal current, clock
        for i, target in enumerate(path[1:]):
            last = i == len(path) - 2
            record = capture if last else None
            duration = move_duration(current, target)
            hold = 2.0 if record else 0.1
            if record is not None:
                record["index"] = len(ordered) + 1
                record["time_s"] = clock + duration + hold
                ordered.append(record)
            segments.append(
                {
                    "start_s": clock,
                    "move_s": duration,
                    "hold_s": hold,
                    "target_qpos": target.tolist(),
                    "capture": record,
                }
            )
            clock += duration + hold
            current = target.copy()

    for use in ("fit", "validation"):
        remaining = [p for p in selected if p["record"]["use"] == use]
        while remaining:
            order = sorted(
                range(len(remaining)),
                key=lambda i: move_duration(current, remaining[i]["q"]),
            )
            chosen = order[0]
            path = None
            for i in order[:6]:
                if checks.path(current, remaining[i]["q"]):
                    chosen = i
                    path = [current.copy(), remaining[i]["q"].copy()]
                    break
            point = remaining.pop(chosen)
            if path is None:
                path = checks.connect(current, point["q"], iterations=400)
            if path is None:
                path = list(reversed(current_home)) + point["home_path"][1:]
                path = checks.shortcut(path)
            add_path(path, point["record"])
            current_home = point["home_path"]
    home = np.zeros(7)
    path = (
        [current.copy(), home]
        if checks.path(current, home)
        else list(reversed(current_home))
    )
    add_path(path, None)
    return segments, ordered, clock


def verify_path(segments, checks):
    data, model = checks.data, checks.model
    data.qpos[:] = 0
    mujoco.mj_fwdPosition(model, data)
    fixed_names = [
        "body_face",
        "left_calibration_board",
        "l_wrist",
        "left_front_camera_link",
        "right_front_camera_link",
    ]
    fixed = {
        name: (data.body(name).xpos.copy(), data.body(name).xmat.copy())
        for name in fixed_names
    }
    count = 0
    origin = np.zeros(7)
    max_step = 0.0
    for segment in segments:
        target = np.asarray(segment["target_qpos"])
        n = max(2, int(np.ceil(np.abs(target - origin).max() / (MAX_STEP / 2))) + 1)
        max_step = max(max_step, float(np.abs(target - origin).max() / (n - 1)))
        for u in np.linspace(0, 1, n):
            q = origin + u * (target - origin)
            if not checks.collision_free(q):
                raise RuntimeError(f"Final path collision at sample {count}")
            for name, (position, rotation) in fixed.items():
                np.testing.assert_allclose(data.body(name).xpos, position, atol=1e-10)
                np.testing.assert_allclose(data.body(name).xmat, rotation, atol=1e-10)
            count += 1
        if segment["capture"] and checks.capture(target) is None:
            raise RuntimeError("Final capture fails visibility or quality")
        origin = target
    np.testing.assert_allclose(origin, np.zeros(7), atol=1e-12)
    return {
        "passed": True,
        "sample_count": count,
        "right_j6_range_deg": np.rad2deg([
            min(0.0, min(s["target_qpos"][5] for s in segments)),
            max(0.0, max(s["target_qpos"][5] for s in segments)),
        ]).tolist(),
        "right_j6_upper_limit_deg": float(np.rad2deg(checks.hi[5])),
        "max_joint_sample_step_rad": max_step,
        "fixed_bodies_checked": fixed_names,
        "hands_and_both_holders_included": True,
        "baseline_overlaps": [
            {
                "geom_ids": [int(v) for v in key],
                "body_names": [model.body(model.geom_bodyid[g]).name for g in key],
                "depth_m": depth,
            }
            for key, depth in checks.baseline.items()
        ],
        "existing_overlap_increase_tolerance_m": 0.0005,
        "new_penetration_tolerance_m": 1e-5,
        "continuous_collision_proof": False,
        "dynamics_or_hardware_validated": False,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--output", type=Path, default=DEFAULT_TRAJECTORY.parent
    )
    parser.add_argument("--candidates", type=Path)
    parser.add_argument(
        "--resume",
        action="store_true",
        help="Verify and reuse saved capture records in --output",
    )
    parser.add_argument("--sample-power", type=int, default=20)
    parser.add_argument("--fit-count", type=int, default=96)
    parser.add_argument("--max-fit-count", type=int, default=160)
    parser.add_argument("--validation-count", type=int, default=12)
    args = parser.parse_args()
    if not 31 <= args.fit_count <= args.max_fit_count or args.validation_count < 6:
        parser.error("Require at least 31 fitting and 6 hold-out captures")
    output = args.output.resolve()
    output.relative_to(ROOT)
    if args.resume and not (output / "candidates.npz").is_file():
        parser.error(
            "--resume requires the existing candidate cache and capture records"
        )
    output.mkdir(parents=True, exist_ok=args.resume)
    spec, model, data = build_scene()
    checks = SceneChecks(model, data)
    assert checks.collision_free(np.zeros(7))
    initial_records = []
    if args.resume:
        stored = np.load(output / "candidates.npz", allow_pickle=False)
        if json.loads(str(stored["optics"])) != checks.projection.metadata():
            raise ValueError("Saved captures used different camera assumptions")
        initial_records = [
            json.loads(path.read_text())
            for path in sorted((output / "captures").glob("*.json"))
        ]
        if [r["id"] for r in initial_records] != [
            f"{i:03}" for i in range(1, len(initial_records) + 1)
        ] or any(r["use"] not in ("fit", "validation") for r in initial_records):
            raise ValueError("Saved capture records must be consecutive and typed")
    cache = args.candidates or (output / "candidates.npz" if args.resume else None)
    pool, searched = candidates(checks, args.sample_power, cache)
    np.savez_compressed(
        output / "candidates.npz",
        q=np.array([p["q"] for p in pool]),
        samples=searched,
        optics=json.dumps(checks.projection.metadata()),
        site_constraints=json.dumps(SITE_CONSTRAINTS),
    )
    renderer = HeadRenderer(model)
    try:
        selected, generation = select(
            pool,
            checks,
            renderer,
            output,
            args.fit_count,
            args.max_fit_count,
            args.validation_count,
            initial_records,
        )
    finally:
        renderer.close()
    segments, captures, duration = route(selected, checks)
    verification = verify_path(segments, checks)
    data.qpos[:] = 0
    mujoco.mj_forward(model, data)
    xml = output / "scene.xml"
    xml.write_text(scene_xml(spec))
    reopened = mujoco.MjModel.from_xml_path(str(xml))
    verification = verify_path(segments, SceneChecks(reopened, mujoco.MjData(reopened)))
    plan = {
        "format": "sw1_right_arm_head_calibration_v1",
        "simulation_only": True,
        "joint_names": JOINT_NAMES,
        "initial_qpos": [0.0] * 7,
        "fixed_waist_pose2_rad": [0.6, -0.7, 0, 0],
        "fixed_left_arm_qpos": [0.0] * 7,
        "camera_assumptions": checks.projection.metadata(),
        "head_cameras": {
            eye: {
                "position_base_m": p.tolist(),
                "rotation_base_from_optical": r.tolist(),
            }
            for eye, (p, r) in checks.cameras.items()
        },
        "assembly": scene_metadata(data, BOARD_SIZE),
        "scene": "scene.xml",
        "scene_sha256": digest(xml),
        "source_hashes": {
            str(p): digest(p)
            for p in [
                URDF,
                POSE_CONFIG,
                ROOT / "head_camera_scene.py",
                ROOT / "view_end_board_setup.py",
                ROOT / "head_camera_motion.py",
                ROOT / "plan_head_camera_motion.py",
                ROOT.parent / "common/robot_model.py",
                ROOT.parent / "common/cubemap.py",
            ]
        },
        "generation": {
            **generation,
            "samples": searched,
            "feasible_candidates": len(pool),
            "seed": 20261125,
            "candidate_cache": (
                {"path": str(cache.resolve()), "sha256": digest(cache)} if cache else None
            ),
            "site_limits_applied_before_selection": True,
            "candidate_source": "revalidated cache" if cache else "constrained Sobol search",
            "objective": "maximize per-head-camera fitting-image board union with pose diversity",
            "global_optimum_proven": False,
        },
        "interpolation": "quintic_smoothstep",
        "site_constraints": SITE_CONSTRAINTS,
        "planning_lower_limits_rad": checks.lo.tolist(),
        "planning_upper_limits_rad": checks.hi.tolist(),
        "max_joint_velocity_rad_s": V_MAX,
        "max_joint_acceleration_rad_s2": A_MAX,
        "total_duration_s": duration,
        "segments": segments,
        "captures": captures,
        "verification": verification,
    }
    (output / "trajectory.json").write_text(json.dumps(plan, indent=2) + "\n")
    from sim.Head_calibration.head_camera_coverage import save_report

    save_report(output, plan, model, data)
    print(
        json.dumps(
            {
                "output": str(output),
                "duration_s": duration,
                "generation": generation,
                "verification": verification,
            },
            indent=2,
        ),
        flush=True,
    )


if __name__ == "__main__":
    main()
