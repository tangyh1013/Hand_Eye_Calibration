"""Replan more right-arm stops using measured projection and corner coverage."""

from pathlib import Path
import sys

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

import argparse
from concurrent.futures import ProcessPoolExecutor
import json
import multiprocessing as mp

import mujoco
import numpy as np
from scipy.stats import qmc

from sim.Head_calibration.aligned_head_scene import (
    DEFAULT_PROFILE,
    DEFAULT_ALIGNED_TRAJECTORY,
    read_profile,
    profile_metadata,
    build_scene,
    AlignedChecks,
    AlignedRenderer,
)
from sim.Head_calibration.head_camera_scene import EYES, JOINT_NAMES
from sim.Head_calibration.head_camera_motion import V_MAX, A_MAX
from sim.Head_calibration.head_camera_site_limits import SITE_CONSTRAINTS
from sim.Head_calibration.plan_head_camera_motion import (
    select,
    route,
    verify_path,
    scene_xml,
    digest,
)
from sim.Head_calibration.view_end_board_setup import scene_metadata, BOARD_SIZE
from sim.common.robot_model import URDF, POSE_CONFIG

ROOT = Path(__file__).resolve().parent
_WORKER_CHECKS = None


def initialize_search(profile):
    global _WORKER_CHECKS
    _, model, data = build_scene(profile)
    _WORKER_CHECKS = AlignedChecks(model, data, profile)


def search_chunk(q_values):
    kept = []
    for q in q_values:
        if _WORKER_CHECKS.capture(q) is not None:
            kept.append(q)
    return np.asarray(kept).reshape(-1, 7)


def candidate_pool(profile, checks, cache, evidence, output, power, workers):
    identity = profile_metadata(profile)
    if (output / "candidates.npz").exists():
        saved = np.load(output / "candidates.npz", allow_pickle=False)
        if json.loads(str(saved["optics"])) != identity:
            raise ValueError("Saved candidates use a different fitted model")
        raw, searched = saved["q"], int(saved["samples"])
    else:
        rng = np.random.default_rng(20261126)
        proposals = [
            qmc.scale(
                qmc.Sobol(7, scramble=True, seed=20261126).random_base2(power),
                checks.lo,
                checks.hi,
            )
        ]
        if cache is not None:
            proposals.append(np.load(cache, allow_pickle=False)["q"])
        if evidence is not None:
            rows = json.loads(evidence.read_text())["observations"]
            seeds = np.array(
                [
                    r["observed_q_rad"][7:]
                    for r in rows
                    if r["eye"] == "left" and r["detected"] and r["use"] == "fit"
                ]
            )
            for sigma in (0.04, 0.10, 0.20, 0.35):
                proposals.append(
                    np.clip(
                        seeds[rng.integers(len(seeds), size=16384)]
                        + rng.normal(0, sigma, (16384, 7)),
                        checks.lo,
                        checks.hi,
                    )
                )
        raw = np.unique(np.round(np.vstack(proposals), 9), axis=0)
        searched = len(raw)
        kept = []
        chunks = [raw[i : i + 8192] for i in range(0, len(raw), 8192)]
        with ProcessPoolExecutor(
            max_workers=workers,
            mp_context=mp.get_context("spawn"),
            initializer=initialize_search,
            initargs=(profile,),
        ) as pool:
            for i, result in enumerate(pool.map(search_chunk, chunks), 1):
                kept.append(result)
                print(
                    f"[search] {min(i * 8192, searched)}/{searched}; feasible {sum(len(x) for x in kept)}",
                    flush=True,
                )
        raw = np.concatenate(kept)
        np.savez_compressed(
            output / "candidates.npz",
            q=raw,
            samples=searched,
            optics=json.dumps(identity),
        )
    pool = []
    for q in raw:
        point = checks.capture(q)
        if point is None:
            raise RuntimeError("A searched candidate no longer passes the same gates")
        pool.append(point)
    print(f"[search] verified {len(pool)} candidates", flush=True)
    return pool, searched


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--profile", type=Path, default=DEFAULT_PROFILE)
    parser.add_argument(
        "--output", type=Path, default=DEFAULT_ALIGNED_TRAJECTORY.parent
    )
    parser.add_argument(
        "--seed-cache",
        type=Path,
        default=ROOT.parents[1]
        / "output/sim/Head_calibration/artifacts/head_right_j6_22_search_20261126/candidates_refined.npz",
    )
    parser.add_argument(
        "--evidence",
        type=Path,
        default=ROOT.parents[1] / "output/sim/Head_calibration/artifacts/real_alignment_20261126/observations_recovered.json",
    )
    parser.add_argument("--sample-power", type=int, default=18)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--fit-count", type=int, default=240)
    parser.add_argument("--max-fit-count", type=int, default=360)
    parser.add_argument("--validation-count", type=int, default=24)
    parser.add_argument("--resume", action="store_true")
    args = parser.parse_args()
    if (
        not 31 <= args.fit_count <= args.max_fit_count
        or args.validation_count < 6
        or args.workers < 1
    ):
        parser.error("Require >=31 fit, >=6 held-out observations and positive workers")
    output = args.output.resolve()
    output.relative_to(ROOT)
    output.mkdir(parents=True, exist_ok=args.resume)
    profile = read_profile(args.profile)
    (output / "profile.json").write_bytes(args.profile.read_bytes())
    spec, model, data = build_scene(profile)
    checks = AlignedChecks(model, data, profile)
    if not checks.collision_free(np.zeros(7)):
        raise RuntimeError("Pose2 violates the unchanged collision/joint constraints")
    pool, searched = candidate_pool(
        profile,
        checks,
        args.seed_cache,
        args.evidence,
        output,
        args.sample_power,
        args.workers,
    )
    initial = (
        [
            json.loads(p.read_text())
            for p in sorted((output / "captures").glob("*.json"))
        ]
        if args.resume
        else []
    )
    renderer = AlignedRenderer(model, profile)
    try:
        selected, generation = select(
            pool,
            checks,
            renderer,
            output,
            args.fit_count,
            args.max_fit_count,
            args.validation_count,
            initial,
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
    verification = verify_path(
        segments, AlignedChecks(reopened, mujoco.MjData(reopened), profile)
    )
    assembly = scene_metadata(data, BOARD_SIZE)
    assembly["arms"]["right"]["T_wrist_board_estimated"] = profile["T_wrist_board"]
    assembly["right_board_pose_source"] = (
        "effective fit to measured head-image corners and arm feedback"
    )
    sources = [
        URDF,
        POSE_CONFIG,
        ROOT / "aligned_head_scene.py",
        Path(__file__).resolve(),
        ROOT / "head_camera_motion.py",
        ROOT / "head_camera_scene.py",
        ROOT / "view_end_board_setup.py",
        ROOT / "plan_head_camera_motion.py",
        ROOT.parent / "common/robot_model.py",
        ROOT.parent / "common/cubemap.py",
    ]
    plan = {
        "format": "sw1_right_arm_head_calibration_aligned_v1",
        "simulation_only": True,
        "joint_names": JOINT_NAMES,
        "initial_qpos": [0.0] * 7,
        "fixed_waist_pose2_rad": [0.6, -0.7, 0, 0],
        "fixed_left_arm_qpos": [0.0] * 7,
        "camera_assumptions": profile_metadata(profile),
        "assembly": assembly,
        "head_cameras": {
            eye: {
                "position_base_m": p.tolist(),
                "rotation_base_from_optical": R.tolist(),
            }
            for eye, (p, R) in checks.cameras.items()
        },
        "alignment_profile": "profile.json",
        "alignment_profile_sha256": digest(output / "profile.json"),
        "scene": "scene.xml",
        "scene_sha256": digest(xml),
        "source_hashes": {str(path): digest(path) for path in sources},
        # The shared selector retains its legacy candidate_board_union_estimate
        # key. For this schema its footprints are INNER-CORNER hulls, as the
        # objective below states; measured plate coverage is in statistics only.
        "generation": {
            **generation,
            "samples": searched,
            "feasible_candidates": len(pool),
            "objective": "maximize per-eye inner-corner hull coverage, then orientation diversity",
            "site_limits_applied_before_selection": True,
            "global_optimum_proven": False,
            "new_hardware_validation": False,
            "requested_min_fit_count": args.fit_count,
            "planning_rules": profile["planning"],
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
    # Replace the nominal-model prose emitted by the shared legacy report helper.
    lines = [
        "# Head trajectory aligned to real captures",
        "",
        f"{generation['fit_count']} fit + {generation['validation_count']} validation stops; {duration / 60:.2f} minutes.",
        "Only the right arm moves; J6 <= +22 degrees; 2 s stable dwell at every capture.",
        "Selection maximizes inner-corner coverage. White margins are reported separately.",
        "Dark image margins show the conservative observed-corner envelope, not the theoretical lens FOV.",
        "The CAD head shell lacks a transparent aperture; it is excluded only from optical rendering/rays. All collision geometry remains active.",
        "Fitted optics and the effective board mounting are provisional; new captures have not yet validated this trajectory.",
        "",
    ]
    for eye in EYES:
        stats = plan["statistics"][eye]
        lines.append(
            f"{eye}: corner-hull union {stats['fit_corner_hull_union_fraction']:.2%}; plate union {stats['fit_board_union_fraction']:.2%}."
        )
    (output / "report.md").write_text("\n".join(lines) + "\n")
    print(
        json.dumps(
            {
                "output": str(output),
                "captures": len(captures),
                "duration_s": duration,
                "statistics": plan["statistics"],
                "verification": verification,
            },
            indent=2,
        ),
        flush=True,
    )


if __name__ == "__main__":
    main()
