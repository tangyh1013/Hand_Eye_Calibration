"""Generate board-facing wrist trajectories and render every accepted capture.

Offline MuJoCo only. Run with MUJOCO_GL=egl and the SDK Python environment.
The fixed camera transform is never aimed or adjusted independently of the wrist.
"""

from pathlib import Path
import sys

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

import argparse
import hashlib
import json
import math

import cv2
import mujoco
import numpy as np
from scipy.spatial.distance import cdist
from scipy.spatial.transform import Rotation
from scipy.stats import qmc

from sim.Wrist_calibration.camera_geometry import (
    GEOMETRY_REVISION,
    LENS_POSITION,
    OPTICAL_TO_HOUSING,
    VIEW_CONSTRAINTS,
    camera_assumptions,
    require_board_facing,
)
from sim.Wrist_calibration.view_calibration_setup import (
    BOARD_CENTER,
    BOARD_ROTATION,
    BOARD_SIZE,
    POSE_CONFIG,
    URDF,
    build_scene,
)
from sim.Wrist_calibration.wrist_camera_preview import WristRenderer, camera_pose, project_points as project
from sim.Wrist_calibration.coverage_metrics import TARGET, read_board_mask

ROOT = Path(__file__).resolve().parent
OUTPUT_ROOT = ROOT.parents[1] / "output/sim/Wrist_calibration"
MAX_STEP = 0.015
FIT_COUNT, VALIDATION_COUNT = 48, 6
V_MAX, A_MAX = 0.35, 0.6
x, y = np.meshgrid((np.arange(11) - 5) * 0.06, (np.arange(8) - 3.5) * 0.06)


def board_corners(center):
    return center + np.c_[x.ravel(), y.ravel(), np.zeros(88)] @ BOARD_ROTATION.T


def board_outline(center):
    # Fisheye edges are curved: four projected vertices are insufficient to check
    # that a close board fits. Sample the complete boundary, in cyclic order.
    vertices = np.array(
        [[-0.4, -0.3, 0], [0.4, -0.3, 0], [0.4, 0.3, 0], [-0.4, 0.3, 0]]
    )
    points = np.concatenate(
        [
            a + np.linspace(0, 1, 32, endpoint=False)[:, None] * (b - a)
            for a, b in zip(vertices, np.roll(vertices, -1, axis=0))
        ]
    )
    return center + points @ BOARD_ROTATION.T


CORNERS = board_corners(BOARD_CENTER)
OUTLINE = board_outline(BOARD_CENTER)


class SceneChecks:
    def __init__(self, model, data):
        self.model, self.data = model, data
        self.center = data.body("calibration_board").xpos.copy()
        self.corners, self.outline = (
            board_corners(self.center),
            board_outline(self.center),
        )
        self.robot_geoms = np.flatnonzero(model.geom_type == mujoco.mjtGeom.mjGEOM_MESH)
        self.baseline = {}
        for c in data.contact:
            if any(
                model.geom_bodyid[g] in (0, model.body("calibration_board").id)
                for g in c.geom
            ):
                continue
            key = tuple(sorted(c.geom))
            self.baseline[key] = min(self.baseline.get(key, 0.0), float(c.dist))
        self.ray_groups = np.array([1, 1, 0, 0, 1, 1], dtype=np.uint8)

    def unobstructed(self, position, points):
        delta = points - position
        lengths = np.linalg.norm(delta, axis=1)
        distances = np.zeros(len(points))
        ids = np.zeros(len(points), dtype=np.int32)
        mujoco.mj_multiRay(
            self.model,
            self.data,
            position,
            (delta / lengths[:, None]).ravel(),
            self.ray_groups,
            True,
            -1,
            ids,
            distances,
            len(points),
            3,
        )
        return not np.any((distances >= 0) & (distances < lengths - 1e-5))

    def pose(self, q):
        self.data.qpos[:] = q
        mujoco.mj_fwdPosition(self.model, self.data)
        for side in ("left", "right"):
            position, rotation = camera_pose(self.data, side)
            try:
                require_board_facing(position, rotation, self.center)
            except ValueError:
                return False
            outline = project(self.outline, position, rotation)
            if np.any(outline < [8, 8]) or np.any(outline > [631, 471]):
                return False
            if not self.unobstructed(
                position, np.vstack([self.outline[::16], self.center])
            ):
                return False
        for c in self.data.contact:
            key = tuple(sorted(c.geom))
            allowed = self.baseline[key] - 0.0005 if key in self.baseline else -1e-5
            if c.dist < allowed:
                return False
        if self.board_clearance() < 0.02 - 1e-10:
            return False
        return True

    def board_clearance(self):
        """Conservative mesh-AABB separation from the board plane; hands included.

        Every vertex lies inside its transformed local AABB. Its support along
        the plane normal therefore bounds the true closest separation from below.
        This also keeps the robot on the camera-facing side of the whole plane.
        """
        rotations = self.data.geom_xmat[self.robot_geoms].reshape(-1, 3, 3)
        boxes = self.model.geom_aabb[self.robot_geoms]
        centers = self.data.geom_xpos[self.robot_geoms] + np.einsum(
            "nij,nj->ni", rotations, boxes[:, :3]
        )
        normal = BOARD_ROTATION[:, 2]
        local_normal = np.einsum("nij,i->nj", rotations, normal)
        support = np.sum(np.abs(local_normal) * boxes[:, 3:], axis=1)
        return float(np.min((self.center - centers) @ normal - support) - 0.0002)

    def path(self, origin, target):
        n = max(2, int(np.ceil(np.abs(target - origin).max() / MAX_STEP)) + 1)
        return all(
            self.pose(origin + u * (target - origin)) for u in np.linspace(0, 1, n)
        )


def candidates(model, data, checks, side, power):
    suffix = side[0]
    addresses = np.array(
        [model.joint(f"arm_j{i}_{suffix}").qposadr[0] for i in range(1, 8)]
    )
    # Include lateral sweeps and sensor roll for cumulative edge coverage. Optics
    # remain rigid to the wrist; pitch, board distance and visibility are FK checks.
    lo = np.array([-1.5, -0.23, -1.2, -0.6, -1.4, -0.75, -1.15])
    hi = np.array([1.0, 1.4, 1.2, 1.8, 1.4, 0.58, 1.15])
    if side == "right":
        lo[1], hi[1] = -hi[1], -lo[1]
    lo = np.maximum(lo, model.jnt_range[addresses, 0] + 0.025)
    hi = np.minimum(hi, model.jnt_range[addresses, 1] - 0.025)
    raw = qmc.scale(
        qmc.Sobol(7, scramble=True, seed=20261123).random_base2(power), lo, hi
    )
    pool = []
    for values in np.vstack([np.zeros(7), raw]):
        q = np.zeros(14)
        q[addresses] = values
        data.qpos[:] = q
        mujoco.mj_kinematics(model, data)
        housing = data.body(f"wrist_camera_{suffix}_link")
        rot = housing.xmat.reshape(3, 3)
        position = housing.xpos + rot @ LENS_POSITION[side]
        rotation = rot @ OPTICAL_TO_HOUSING
        if not 0.5 <= np.linalg.norm(checks.center - position) <= 0.9:
            continue
        try:
            metrics = require_board_facing(
                position, rotation, checks.center, margin_deg=1
            )
        except ValueError:
            continue
        if not checks.pose(q) or not checks.unobstructed(position, checks.corners):
            continue
        corners = project(checks.corners, position, rotation)
        grid = corners.reshape(8, 11, 2)
        spacing = min(
            np.linalg.norm(np.diff(grid, axis=0), axis=2).min(),
            np.linalg.norm(np.diff(grid, axis=1), axis=2).min(),
        )
        if spacing < 5:
            continue
        pool.append(
            dict(
                q=q,
                position=position.copy(),
                rotation=rotation.copy(),
                corners=corners,
                min_spacing=float(spacing),
                projected_board_fraction=float(
                    cv2.contourArea(
                        project(checks.outline, position, rotation).astype(np.float32)
                    )
                )
                / (640 * 480),
                metrics=metrics,
            )
        )
    print(
        f"{side}: {len(pool)} board-facing candidates from {len(raw)} samples",
        flush=True,
    )
    return pool


def select(pool, model, data, checks, renderer, side, output, min_board_fraction=0.0):
    pool = [p for p in pool if p["projected_board_fraction"] >= min_board_fraction]
    if len(pool) < FIT_COUNT + VALIDATION_COUNT:
        raise RuntimeError(f"{side}: insufficient board-facing candidates")
    home = np.zeros(14)
    rotations = np.array([p["rotation"] for p in pool])
    relative = Rotation.from_matrix(rotations[0].T @ rotations).as_rotvec()
    features = np.c_[np.array([p["position"] for p in pool]) * 4, relative * 1.5]
    footprints = np.zeros((len(pool), 120, 160), dtype=np.uint8)
    for i, point in enumerate(pool):
        cv2.fillPoly(
            footprints[i],
            [
                (project(checks.outline, point["position"], point["rotation"]) / 4)
                .round()
                .astype(np.int32)
            ],
            1,
        )
    seen = np.zeros((120, 160), dtype=np.uint8)
    actual_seen = np.zeros((480, 640), dtype=np.uint8)
    used = set()
    selected_indices = []
    selected = []
    current = home.copy()
    rejects = dict(path=0, corners=0)
    fit_count = validation_count = 0
    while (
        fit_count < FIT_COUNT
        or actual_seen.mean() < TARGET
        or validation_count < VALIDATION_COUNT
    ):
        is_fit = fit_count < FIT_COUNT or actual_seen.mean() < TARGET
        if is_fit and fit_count >= 96:
            raise RuntimeError(
                f"{side}: target not reached after {fit_count} fit images: {actual_seen.mean():.3%}"
            )
        if selected_indices:
            score = cdist(features, features[selected_indices]).min(axis=1)
        else:
            score = np.zeros(len(pool))
        if is_fit and actual_seen.mean() < TARGET + 0.005:
            score += 1000 * np.mean(footprints & (1 - seen), axis=(1, 2))
        for i in used:
            score[i] = -np.inf
        if not np.isfinite(score).any():
            raise RuntimeError(
                f"{side}: only {len(selected)} valid connected captures; coverage {actual_seen.mean():.3%}, {rejects}"
            )
        index = int(score.argmax())
        used.add(index)
        p = pool[index]
        # Verify entry, every transition and the eventual return, including view angles.
        if not checks.path(p["q"], home):
            rejects["path"] += 1
            continue
        via_pose2 = not checks.path(current, p["q"])
        # Both paths through pose2 have already been checked, in either direction.
        # The exported plan includes this transit when the direct path is invalid.
        data.qpos[:] = p["q"]
        mujoco.mj_fwdPosition(model, data)
        frame = renderer.render_camera(data, side)
        found, corners = cv2.findChessboardCornersSB(
            cv2.cvtColor(frame, cv2.COLOR_RGB2GRAY),
            (11, 8),
            cv2.CALIB_CB_NORMALIZE_IMAGE,
        )
        if not found:
            rejects["corners"] += 1
            continue
        distances = cdist(p["corners"], corners.reshape(-1, 2))
        error = float(distances.min(axis=1).max())
        if error > 1.5 or len(set(distances.argmin(axis=1))) != 88:
            rejects["corners"] += 1
            continue
        board_mask = renderer.render_board_mask(data, side)
        board_fraction = float(board_mask.mean())
        if board_fraction < min_board_fraction:
            rejects["corners"] += 1
            continue
        selected_indices.append(index)
        if is_fit:
            actual_seen |= board_mask
            seen = cv2.resize(actual_seen, (160, 120), interpolation=cv2.INTER_NEAREST)
            fit_count += 1
        else:
            validation_count += 1
        current = p["q"].copy()
        number = len(selected) + 1
        image_path = output / "captures" / side / f"{number:03}.png"
        image_path.parent.mkdir(parents=True, exist_ok=True)
        if not cv2.imwrite(str(image_path), cv2.cvtColor(frame, cv2.COLOR_RGB2BGR)):
            raise OSError(f"Could not write {image_path}")
        mask_path = output / "masks" / side / f"{number:03}.png"
        mask_path.parent.mkdir(parents=True, exist_ok=True)
        if not cv2.imwrite(str(mask_path), board_mask * 255):
            raise OSError(f"Could not write {mask_path}")
        gripper = data.body(f"arm_link7_{side[0]}")
        transform = np.eye(4)
        transform[:3, :3], transform[:3, 3] = gripper.xmat.reshape(3, 3), gripper.xpos
        optical = np.eye(4)
        optical[:3, :3], optical[:3, 3] = (
            camera_pose(data, side)[1],
            camera_pose(data, side)[0],
        )
        capture = {
            "id": f"{side}_{number:03}",
            "index": number,
            "use": "fit" if is_fit else "validation",
            "via_pose2": via_pose2,
            "image_path": str(image_path.relative_to(OUTPUT_ROOT)),
            "image_sha256": hashlib.sha256(image_path.read_bytes()).hexdigest(),
            "board_mask_path": str(mask_path.relative_to(OUTPUT_ROOT)),
            "board_mask_sha256": hashlib.sha256(mask_path.read_bytes()).hexdigest(),
            "board_pixel_fraction": board_fraction,
            "fit_board_union_fraction_after_capture": float(actual_seen.mean()),
            "robot_board_clearance_lower_bound_m": checks.board_clearance(),
            "position": p["position"].tolist(),
            "rotation": p["rotation"].tolist(),
            "min_spacing": p["min_spacing"],
            "max_corner_error_px": error,
            "predicted_corners_px": p["corners"].tolist(),
            "detected_corners_px": corners.reshape(-1, 2).tolist(),
            "gripper_frame": f"arm_link7_{side[0]}",
            "T_base_gripper_planned": transform.tolist(),
            "T_base_optical_nominal": optical.tolist(),
            **p["metrics"],
        }
        selected.append((p["q"], capture))
        if number % 6 == 0 or number == 1:
            print(
                f"{side}: {fit_count} fit + {validation_count} validation, actual union {actual_seen.mean():.3%}; rejected {rejects}",
                flush=True,
            )
    return selected


def statistics(selected):
    captures = [c for _, c in selected]
    union = np.zeros((480, 640), np.uint8)
    board_union = np.zeros_like(union, dtype=bool)
    areas = []
    for c in captures:
        hull = cv2.convexHull(np.array(c["detected_corners_px"], np.float32))
        areas.append(float(cv2.contourArea(hull)) / (640 * 480))
        if c["use"] == "fit":
            board_union |= read_board_mask(c)
            rounded = np.array(c["detected_corners_px"]).round().astype(np.int32)
            cv2.fillConvexPoly(union, cv2.convexHull(rounded), 1)
    positions = np.array([c["position"] for c in captures])
    rotations = np.array([c["rotation"] for c in captures])
    rotvec = Rotation.from_matrix(rotations[0].T @ rotations).as_rotvec()
    return {
        "capture_count": len(captures),
        "fit_count": sum(c["use"] == "fit" for c in captures),
        "validation_count": sum(c["use"] == "validation" for c in captures),
        "fit_board_mask_union_fraction": float(board_union.mean()),
        "fit_board_mask_union_pixels": int(board_union.sum()),
        "cumulative_board_coverage_target_met": bool(board_union.mean() >= TARGET),
        "fit_corner_hull_union_fraction": float(union.mean()),
        "single_frame_inner_corner_hull_area_fraction_range": [min(areas), max(areas)],
        "single_frame_board_pixel_fraction_range": [
            min(c["board_pixel_fraction"] for c in captures),
            max(c["board_pixel_fraction"] for c in captures),
        ],
        "robot_board_clearance_lower_bound_m": min(
            c["robot_board_clearance_lower_bound_m"] for c in captures
        ),
        "camera_to_board_center_m_range": [
            min(c["camera_to_board_center_m"] for c in captures),
            max(c["camera_to_board_center_m"] for c in captures),
        ],
        "camera_position_xyz_m_bounds": [
            positions.min(0).tolist(),
            positions.max(0).tolist(),
        ],
        "relative_rotation_vector_singular_values": np.linalg.svd(
            rotvec - rotvec.mean(0), compute_uv=False
        ).tolist(),
        "max_board_center_off_axis_deg": max(
            c["board_center_off_axis_deg"] for c in captures
        ),
        "optical_elevation_deg_range": [
            min(c["optical_elevation_deg"] for c in captures),
            max(c["optical_elevation_deg"] for c in captures),
        ],
    }


def move_duration(origin, target):
    delta = float(np.abs(target - origin).max())
    return max(
        2.0,
        1.875 * delta / V_MAX,
        math.sqrt(10 / math.sqrt(3) * delta / A_MAX),
    )


def order_captures(selected, checks):
    """Visit nearby validated poses, keeping held-out views after the fitting set."""
    current = np.zeros(14)
    ordered = []
    union = np.zeros((480, 640), dtype=bool)
    for use in ("fit", "validation"):
        remaining = [item for item in selected if item[1]["use"] == use]
        while remaining:
            indices = sorted(
                range(len(remaining)),
                key=lambda i: move_duration(current, remaining[i][0]),
            )
            chosen, via_pose2 = indices[0], True
            for index in indices:
                if checks.path(current, remaining[index][0]):
                    chosen, via_pose2 = index, False
                    break
            target, capture = remaining.pop(chosen)
            if via_pose2 and not (
                checks.path(current, np.zeros(14)) and checks.path(np.zeros(14), target)
            ):
                raise ValueError("No validated transition through pose2")
            capture["via_pose2"] = via_pose2
            capture["index"] = len(ordered) + 1
            if use == "fit":
                union |= read_board_mask(capture)
            capture["fit_board_union_fraction_after_capture"] = float(union.mean())
            ordered.append((target, capture))
            current = target
    return ordered


def make_segments(selected, side, clock):
    waypoints = []
    for target, capture in selected:
        if capture["via_pose2"]:
            waypoints.append((np.zeros(14), None))
        waypoints.append((target, capture))
    waypoints.append((np.zeros(14), None))
    current = np.zeros(14)
    segments = []
    for target, capture in waypoints:
        move = move_duration(current, target)
        hold = 1.0 if capture is not None else 0.3
        if capture:
            capture["time_s"] = clock + move + hold
        segments.append(
            dict(
                start_s=clock,
                end_s=clock + move + hold,
                move_s=move,
                hold_s=hold,
                side=side,
                target_qpos=target.tolist(),
                capture=capture,
            )
        )
        clock += move + hold
        current = target
    return segments, clock


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--output", type=Path, default=OUTPUT_ROOT / "artifacts/calibration_motion"
    )
    parser.add_argument("--sample-power", type=int, default=19)
    parser.add_argument(
        "--board-center", nargs=3, type=float, default=BOARD_CENTER.tolist()
    )
    parser.add_argument(
        "--min-board-fraction",
        type=float,
        default=0.0,
        help="Minimum actual board pixel area per capture, between 0 and 1",
    )
    args = parser.parse_args()
    if (
        not np.isfinite(args.min_board_fraction)
        or not 0 <= args.min_board_fraction <= 1
    ):
        parser.error("--min-board-fraction must be between 0 and 1")
    output = args.output.resolve()
    output.relative_to(OUTPUT_ROOT)
    output.mkdir(parents=True, exist_ok=False)
    spec, model, data = build_scene(movable_arms=True, board_center=args.board_center)
    checks = SceneChecks(model, data)
    if not checks.pose(np.zeros(14)):
        raise ValueError(
            "The proposed board placement fails the pose2 entry view/clearance checks"
        )
    segments, stats, pool_counts = [], {}, {}
    clock = 0.0
    renderer = WristRenderer(model)
    try:
        for side in ("left", "right"):
            pool = candidates(model, data, checks, side, args.sample_power)
            pool_counts[side] = len(pool)
            np.savez_compressed(
                output / f"candidates_{side}.npz", q=[p["q"] for p in pool]
            )
            selected = select(
                pool,
                model,
                data,
                checks,
                renderer,
                side,
                output,
                args.min_board_fraction,
            )
            selected = order_captures(selected, checks)
            stats[side] = statistics(selected)
            started = clock
            side_segments, clock = make_segments(selected, side, clock)
            segments.extend(side_segments)
            stats[side]["duration_s"] = clock - started
    finally:
        renderer.close()
    plan = {
        "format": "sw1_wrist_calibration_preview_v1",
        "geometry_revision": GEOMETRY_REVISION,
        "simulation_only": True,
        "source_urdf": str(URDF),
        "source_urdf_sha256": hashlib.sha256(URDF.read_bytes()).hexdigest(),
        "pose_config_sha256": hashlib.sha256(POSE_CONFIG.read_bytes()).hexdigest(),
        "fixed_waist_pose2_rad": [0.6, -0.7, 0, 0],
        "board": {
            "model": "Q12-800-60",
            "center_base_m": checks.center.tolist(),
            "rotation_world_from_board": BOARD_ROTATION.tolist(),
            "outer_size_m": BOARD_SIZE.tolist(),
            "square_size_m": 0.06,
            "inner_corners": [11, 8],
        },
        "camera_assumptions": camera_assumptions(),
        "view_constraints": VIEW_CONSTRAINTS,
        "joint_names": [model.joint(i).name for i in range(model.njnt)],
        "initial_qpos": np.zeros(14).tolist(),
        "interpolation": "quintic_smoothstep",
        "max_joint_velocity_rad_s": V_MAX,
        "max_joint_acceleration_rad_s2": A_MAX,
        "total_duration_s": clock,
        "statistics": stats,
        "segments": segments,
        "generation": {
            "sampling": "scrambled Sobol; greedy per-camera board-mask union, pose diversity, FK, collision and visibility checks",
            "seed": 20261123,
            "samples_per_arm": 2**args.sample_power,
            "feasible_candidate_count": pool_counts,
            "minimum_fit_image_count_per_arm": FIT_COUNT,
            "held_out_image_count_per_arm": VALIDATION_COUNT,
            "coverage_is_single_frame_area": False,
            "coverage_definition": "union of actual board segmentation pixels across fit captures, computed separately per camera",
            "target_cumulative_board_fraction": TARGET,
            "capture_order": "nearest feasible joint-space transition; fit set before held-out validation; pose2 transit only if needed",
            "min_board_pixel_fraction": args.min_board_fraction,
        },
        "collision_check": {
            "method": "sampled convex visual mesh contacts",
            "hands_included": True,
            "max_joint_sample_step_rad": MAX_STEP,
            "new_penetration_tolerance_m": 1e-5,
            "existing_overlap_depth_increase_tolerance_m": 0.0005,
            "minimum_robot_board_clearance_m": 0.02,
            "baseline_overlaps": [
                {"geom_ids": [int(g) for g in key], "signed_distance_m": depth}
                for key, depth in checks.baseline.items()
            ],
            "continuous_collision_proof": False,
            "dynamics_or_hardware_validated": False,
        },
    }
    (output / "trajectory.json").write_text(json.dumps(plan, indent=2) + "\n")
    (output / "sw1_v2_motion_scene.xml").write_text(spec.to_xml())
    print(json.dumps({"duration_s": clock, "statistics": stats}, indent=2), flush=True)


if __name__ == "__main__":
    main()
