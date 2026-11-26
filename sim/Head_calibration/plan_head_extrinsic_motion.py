"""Plan data collection for later head extrinsics, with intrinsics held fixed."""

from pathlib import Path
import sys

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

import argparse
import json

import mujoco
import numpy as np

from sim.Head_calibration.aligned_head_scene import (
    DEFAULT_ALIGNED_TRAJECTORY, AlignedMotion, AlignedRenderer,
    build_scene, profile_metadata,
)
from sim.Head_calibration.head_extrinsic_motion import (
    DEFAULT_EXTRINSIC_TRAJECTORY, EXTRINSIC_RULES, ExtrinsicChecks,
    motion_excitation, pose_features,
)
from sim.Head_calibration.head_camera_scene import EYES
from sim.Head_calibration.plan_head_camera_motion import (
    digest, route, save_capture, scene_xml, transform, verify_path,
)


def select_poses(pool, checks, renderer, output, fit_count, validation_count):
    """Farthest-point sampling in board SE(3), including roll, then native RGB validation."""
    features = pose_features(pool)
    used = np.zeros(len(pool), bool)
    distance = np.full(len(pool), np.inf)
    quality = np.array([
        min(v["min_corner_spacing_px"] for v in p["metrics"].values()) for p in pool
    ])
    selected = []
    rejects = {"full_geometry": 0, "home_path": 0, "native_detection": 0}
    while len(selected) < fit_count + validation_count:
        # First pose is near the feasible set's centre. Subsequent poses maximize
        # minimum distance to accepted poses; pitch only breaks close ties.
        score = (
            distance * (0.95 + 0.05 * np.minimum(quality / 15, 1))
            if selected else -np.linalg.norm(features - features.mean(0), axis=1)
        )
        score[used] = -np.inf
        if not np.isfinite(score).any():
            raise RuntimeError(f"Candidate pool exhausted: {rejects}")
        index = int(score.argmax())
        used[index] = True
        point = checks.capture(pool[index]["q"])
        if point is None:
            rejects["full_geometry"] += 1
            continue
        home_path = checks.connect(np.zeros(7), point["q"], iterations=900)
        if home_path is None:
            rejects["home_path"] += 1
            continue
        use = "fit" if len(selected) < fit_count else "validation"
        result = save_capture(output, len(selected) + 1, use, point, renderer, checks)
        if result is None:
            rejects["native_detection"] += 1
            continue
        record, _ = result
        record["T_body_face_r_wrist"] = (
            np.linalg.inv(transform(checks.data, "body_face"))
            @ np.asarray(record["T_base_wrist"])
        ).tolist()
        (output / "captures" / f"{record['id']}.json").write_text(json.dumps(record, indent=2) + "\n")
        selected.append({"record": record, "q": point["q"], "home_path": home_path})
        distance = np.minimum(distance, np.linalg.norm(features - features[index], axis=1))
        print(f"[extrinsic] {len(selected)}/{fit_count + validation_count} {use}; rejected {rejects}", flush=True)
    return selected, rejects


def write_report(output, plan):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from scipy.spatial.transform import Rotation

    fit = [c for c in plan["captures"] if c["use"] == "fit"]
    poses = np.array([c["T_body_face_r_wrist"] for c in fit])
    excitation = motion_excitation(poses)
    if not excitation["multi_axis_excitation_passed"]:
        raise RuntimeError("Selected fitting poses have insufficient multi-axis excitation")
    plan["extrinsic_excitation"] = excitation
    (output / "extrinsic_excitation.json").write_text(json.dumps(excitation, indent=2) + "\n")
    fig = plt.figure(figsize=(12, 5), constrained_layout=True)
    ax = fig.add_subplot(121, projection="3d")
    for use, color in (("fit", "#159e86"), ("validation", "#e68125")):
        subset = [c for c in plan["captures"] if c["use"] == use]
        q = np.array([c["T_body_face_r_wrist"] for c in subset])
        ax.scatter(*q[:, :3, 3].T, color=color, label=f"{use}: {len(q)}")
    ax.set(xlabel="body_face x (m)", ylabel="y (m)", zlabel="z (m)", title="Measured wrist poses will replace these simulated poses")
    ax.legend()
    ax = fig.add_subplot(122, projection="3d")
    vectors = np.rad2deg(Rotation.from_matrix(poses[0, :3, :3].T @ poses[:, :3, :3]).as_rotvec())
    ax.scatter(*vectors.T, c=np.arange(len(vectors)), cmap="viridis")
    ax.set(xlabel="rx (deg)", ylabel="ry (deg)", zlabel="rz (deg)", title="Fit rotation vectors relative to first capture")
    fig.savefig(output / "extrinsic_pose_diversity.png", dpi=150)
    plt.close(fig)
    lines = [
        "# Head extrinsic-only collection plan", "",
        f"{len(fit)} fitting + {len(plan['captures']) - len(fit)} held-out poses; {plan['total_duration_s'] / 60:.2f} minutes at speed 1, excluding startup/settling.",
        "Right arm moves; left arm stays at pose2. J6 <= +22 degrees. Both native cameras: 1632x1264 at 60 Hz.",
        "Each capture holds 2 s; real acquisition selects one exposure per eye after 1 s of continuous stability.",
        "Collect first, solve offline later. Formal intrinsics are not required for capture and must be supplied for the later extrinsic solver.",
        "The empirical optics and effective board mount are used ONLY for planning; neither is a final calibration result.",
        "Later unknowns: T_body_face_camera_left, T_body_face_camera_right and shared T_r_wrist_board, with K/D fixed.",
        "Image timestamps and measured wrist FK are paired per camera. Waist motor data is neither controlled nor recorded.",
        "The nominal board frame is centred in the simulation; real calibration object coordinates start at the first inner corner. Estimate the real mount rather than substituting the nominal transform.",
        "Selection maximizes spatial and rotational diversity inside the visible region. Coverage is a diagnostic, not the selection objective.",
        "The fit/validation assignment is determined before collecting images. Validation poses are excluded from the solve.",
        "", f"Geometry excitation: {json.dumps(excitation)}", "",
    ]
    for eye in EYES:
        views = [c["views"][eye] for c in plan["captures"]]
        lines.append(f"{eye}: distance {min(v['distance_m'] for v in views):.3f}–{max(v['distance_m'] for v in views):.3f} m; minimum pitch {min(v['min_corner_spacing_px'] for v in views):.2f} px; max incidence {max(v['incidence_deg'] for v in views):.1f} degrees; all 88 corners detected in each simulated image.")
    (output / "report.md").write_text("\n".join(lines) + "\n")
    (output / "trajectory.json").write_text(json.dumps(plan, indent=2) + "\n")


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, default=DEFAULT_ALIGNED_TRAJECTORY)
    parser.add_argument("--output", type=Path, default=DEFAULT_EXTRINSIC_TRAJECTORY.parent)
    parser.add_argument("--fit-count", type=int, default=60)
    parser.add_argument("--validation-count", type=int, default=12)
    args = parser.parse_args(argv)
    if args.fit_count < 31 or args.validation_count < 6:
        parser.error("Require >=31 fitting poses and >=6 independent validation poses")
    source = json.loads(args.source.read_text())
    for filename, expected in source["source_hashes"].items():
        if digest(Path(filename)) != expected:
            raise ValueError(f"Source model changed: {filename}")
    template_model = mujoco.MjModel.from_xml_path(str(args.source.parent / source["scene"]))
    motion = AlignedMotion(args.source, template_model)
    profile = motion.profile
    spec, model, data = build_scene(profile)
    checks = ExtrinsicChecks(model, data, profile)
    cached = np.load(args.source.parent / "candidates.npz", allow_pickle=False)
    if json.loads(str(cached["optics"])) != profile_metadata(profile):
        raise ValueError("Proposal cache has a different optical model")
    pool = []
    for q in cached["q"]:
        point = checks.capture(q, full=False)
        if point is not None:
            pool.append(point)
    print(f"[extrinsic] {len(pool)}/{len(cached['q'])} proposals meet clarity and central-region gates", flush=True)
    output = args.output.resolve()
    output.mkdir(parents=True, exist_ok=False)
    (output / "profile.json").write_bytes((args.source.parent / source["alignment_profile"]).read_bytes())
    renderer = AlignedRenderer(model, profile)
    try:
        selected, rejects = select_poses(pool, checks, renderer, output, args.fit_count, args.validation_count)
    finally:
        renderer.close()
    segments, captures, duration = route(selected, checks)
    data.qpos[:] = 0
    mujoco.mj_forward(model, data)
    xml = output / "scene.xml"
    xml.write_text(scene_xml(spec))
    reopened = mujoco.MjModel.from_xml_path(str(xml))
    verification = verify_path(segments, ExtrinsicChecks(reopened, mujoco.MjData(reopened), profile))
    # Same robot, empirical optics and attachment as the verified source model.
    # Replace all trajectory-dependent fields, retaining model provenance.
    plan = {k: v for k, v in source.items() if k not in ("statistics", "generation", "segments", "captures", "verification")}
    sources = dict(source["source_hashes"])
    for file in (Path(__file__).resolve(), Path(__file__).with_name("head_extrinsic_motion.py")):
        sources[str(file)] = digest(file)
    plan.update(
        calibration_task="head_extrinsic_only",
        offline_calibration={
            "solve_during_capture": False,
            "formal_intrinsics_status": "to_be_supplied_later",
            "intrinsics_fixed_during_later_solve": True,
            "reference_frame": "body_face",
            "unknowns": ["T_body_face_camera_left", "T_body_face_camera_right", "T_r_wrist_board"],
            "equation": "T_body_face_camera @ T_camera_board_i = T_body_face_r_wrist_i @ T_r_wrist_board",
        },
        source_hashes=sources, scene_sha256=digest(xml),
        alignment_profile="profile.json", alignment_profile_sha256=digest(output / "profile.json"),
        total_duration_s=duration, segments=segments, captures=captures, verification=verification,
        generation={
            "fit_count": args.fit_count, "validation_count": args.validation_count,
            "objective": "clear stereo corners and max-min SE3 pose diversity; coverage is secondary",
            "selection_rejects": rejects, "feasible_quality_candidates": len(pool),
            "planning_rules": EXTRINSIC_RULES,
            "site_limits_applied_before_selection": True, "new_hardware_validation": False,
            "global_optimum_proven": False,
            "proposal_source_sha256": digest(args.source.parent / "candidates.npz"),
        },
    )
    from sim.Head_calibration.head_camera_coverage import save_report
    save_report(output, plan, model, data)
    write_report(output, plan)
    print(json.dumps({"output": str(output), "stops": len(captures), "duration_s": duration, "verification": verification, "excitation": plan["extrinsic_excitation"]}, indent=2), flush=True)


if __name__ == "__main__":
    main()
