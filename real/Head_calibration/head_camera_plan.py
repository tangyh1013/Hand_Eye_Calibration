"""Home both arms, then replay the right palm board with the left arm at pose2."""

from dataclasses import dataclass
import json
from pathlib import Path

import numpy as np


from real.common.motion import (
    ARM_GROUP_NAMES,
    ARM_NAMES,
    HOME_POSITION_TOLERANCE,
    MotionPlan,
    Segment,
    digest,
    joints,
    number,
    sdk_urdf_path,
    validate_arm_config,
    vector,
)
from sim.Head_calibration.head_camera_site_limits import (
    RIGHT_J6_UPPER_RAD, SITE_CONSTRAINTS, apply_site_limits,
)
from real.common.paths import HEAD_LEGACY_PLAN

CAPTURE_DWELL_S = 2.0
SIM_DIR = Path(__file__).resolve().parents[2] / "sim/Head_calibration"
SIM_PLAN = HEAD_LEGACY_PLAN


def validate_assembly(actual, expected):
    """Keep metadata exact; tolerate platform roundoff only in computed poses."""
    if {k: v for k, v in actual.items() if k != "arms"} != {
        k: v for k, v in expected.items() if k != "arms"
    } or actual["arms"].keys() != expected["arms"].keys():
        raise ValueError("Board assembly differs from the planned configuration")
    for side, poses in actual["arms"].items():
        reference = expected["arms"][side]
        if poses.keys() != reference.keys():
            raise ValueError(f"Board assembly pose fields differ: {side}")
        for name, values in poses.items():
            a, b = np.asarray(values), np.asarray(reference[name])
            if a.shape != b.shape or not np.allclose(a, b, rtol=0, atol=1e-12):
                raise ValueError(f"Board assembly pose differs: {side}.{name}")


@dataclass(frozen=True)
class HeadPlan(MotionPlan):
    geometry_verification: dict
    assembly: dict
    camera_assumptions: dict
    calibration_task: str = "head_intrinsic_and_extrinsic"
    planning_profile: dict | None = None

    @property
    def groups(self):
        return ARM_GROUP_NAMES

    @property
    def joint_names(self):
        return ARM_NAMES

    @property
    def calibration_hold_groups(self):
        return ("left_arm",)

    @property
    def capture_position_tolerance(self):
        return HOME_POSITION_TOLERANCE

    @property
    def capture_reference_frame(self):
        return "body_face"

    @property
    def record_raw_telemetry(self):
        return False

    @property
    def max_velocity(self):
        return 0.30

    @property
    def max_acceleration(self):
        return 0.50

    def export(self):
        return {
            "format": "sw1_head_camera_dual_home_right_arm_real_v2",
            "hardware_validated": False,
            "source_plan": str(self.source_path),
            "source_fingerprints": self.fingerprints,
            "joint_names": self.joint_names,
            "controlled_groups": list(self.groups),
            "startup_homing_groups": list(self.groups),
            "calibration_motion_groups": ["right_arm"],
            "calibration_hold_groups": list(self.calibration_hold_groups),
            "read_only_inputs": ["body_imu"],
            "left_arm_hold_q_rad": [0.0] * 7,
            "capture_reference_frame": self.capture_reference_frame,
            "waist_feedback_used": False,
            "raw_dds_recording_enabled": False,
            "firmware_hold_scope": "SDK global Hold retained for startup/stop/exit",
            "assembly": self.assembly,
            "camera_assumptions": self.camera_assumptions,
            "calibration_task": self.calibration_task,
            "solve_during_capture": False,
            "formal_intrinsics_required_for_capture": False,
            "extrinsic_reference_frame": "body_face",
            "control_hz": 200,
            "speed": self.speed,
            "interpolation": "quintic_smoothstep",
            "max_velocity_rad_s": self.max_velocity * self.speed,
            "max_acceleration_rad_s2": self.max_acceleration * self.speed**2,
            "capture_stable_dwell_s": CAPTURE_DWELL_S,
            "capture_position_tolerance_rad": self.capture_position_tolerance,
            "site_constraints": SITE_CONSTRAINTS,
            "planning_upper_limits_rad": self.upper.tolist(),
            "capture_count": sum(s.capture is not None for s in self.segments),
            "capture_kind": "first native exposure after 1 s continuous stability; two-second dwell",
            "nominal_duration_s": sum(s.move_s + s.hold_s for s in self.segments),
            "geometry_verification": self.geometry_verification,
            "segments": [
                {
                    "move_s": s.move_s,
                    "hold_s": s.hold_s,
                    "left_arm": s.target[:7].tolist(),
                    "right_arm": s.target[7:].tolist(),
                    "capture": s.capture,
                }
                for s in self.segments
            ],
        }


def prepare_head_plan(source_path, config_path, sdk_root, *, speed=0.5):
    """Rebuild geometry from the selected SDK, including on a relocated robot PC."""
    from sim.Head_calibration.head_camera_motion import HeadMotion, SceneChecks
    from sim.Head_calibration.head_camera_scene import build_scene, camera_pose
    from sim.Head_calibration.plan_head_camera_motion import verify_path
    from sim.common.robot_model import URDF, POSE_CONFIG
    from sim.Head_calibration.view_end_board_setup import BOARD_SIZE, scene_metadata

    source_path, config_path, sdk_root = [
        Path(p).resolve() for p in (source_path, config_path, sdk_root)
    ]
    speed = number(speed, "speed", strict=True)
    if speed > 1:
        raise ValueError("speed must be in (0, 1]")
    source = json.loads(source_path.read_text())
    extrinsic = source.get("calibration_task") == "head_extrinsic_only"
    expected_format = (
        "sw1_right_arm_head_calibration_aligned_v1" if extrinsic
        else "sw1_right_arm_head_calibration_v1"
    )
    if source.get("format") != expected_format:
        raise ValueError("Expected the right-arm / fixed head-camera simulation")
    if source.get("site_constraints") != SITE_CONSTRAINTS:
        raise ValueError("Use the replanned head trajectory with the +22 degree J6 site cap")
    hashes = source["source_hashes"]
    urdf_sources = [p for p in hashes if p.endswith(".urdf")]
    if len(urdf_sources) != 1:
        raise ValueError("Expected one source robot URDF")
    urdf = sdk_urdf_path(urdf_sources[0], sdk_root)
    expected = {Path(p).name: h for p, h in hashes.items()}
    if URDF.resolve() != urdf:
        raise ValueError("Imported SDK differs from --sdk-root")
    for path in (
        urdf,
        POSE_CONFIG,
        SIM_DIR / "head_camera_scene.py",
        SIM_DIR / "view_end_board_setup.py",
        SIM_DIR.parent / "common/robot_model.py",
        SIM_DIR.parent / "common/cubemap.py",
    ):
        if digest(path) != expected.get(path.name):
            raise ValueError(f"Simulation source changed: {path}")
    waist = vector(source["fixed_waist_pose2_rad"], 4, "pose2")
    if not np.array_equal(waist, [0.6, -0.7, 0, 0]) or not np.array_equal(
        vector(source["fixed_left_arm_qpos"], 7, "fixed left arm"), np.zeros(7)
    ):
        raise ValueError("Waist and fixed left arm must match pose2")
    if source["interpolation"] != "quintic_smoothstep":
        raise ValueError("Only the verified quintic path is supported")
    profile = None
    if extrinsic:
        from sim.Head_calibration.aligned_head_scene import (
            AlignedMotion, build_scene as build_aligned_scene, read_profile,
        )
        from sim.Head_calibration.head_extrinsic_motion import EXTRINSIC_RULES, ExtrinsicChecks

        if source["generation"]["planning_rules"] != EXTRINSIC_RULES:
            raise ValueError("Extrinsic capture quality rules changed")
        if source["offline_calibration"].get("solve_during_capture") is not False:
            raise ValueError("Extrinsics must be solved offline after collection")
        # Resolve all source hashes relative to this installation rather than
        # the development workstation's absolute paths.
        required = {"head_extrinsic_motion.py", "plan_head_extrinsic_motion.py", "aligned_head_scene.py"}
        if not required <= expected.keys():
            raise ValueError("Extrinsic plan lacks source provenance")
        for original, sha in hashes.items():
            if original.endswith(".urdf"):
                local = urdf
            elif Path(original).name == POSE_CONFIG.name:
                local = POSE_CONFIG
            elif "/sim/" in original:
                local = (SIM_DIR.parent / original.split("/sim/", 1)[1]).resolve()
                local.relative_to(SIM_DIR.parent)
            else:
                raise ValueError(f"Unknown extrinsic source: {original}")
            if digest(local) != sha:
                raise ValueError(f"Simulation source changed: {local}")
        profile = read_profile(source_path.parent / source["alignment_profile"])
        _, model, data = build_aligned_scene(profile)
        motion = AlignedMotion(source_path, model)
        checks = ExtrinsicChecks(model, data, profile)
    else:
        _, model, data = build_scene()
        motion = HeadMotion(source_path, model)
        checks = SceneChecks(model, data)
    if np.any(motion.targets[:, 5] > RIGHT_J6_UPPER_RAD + 1e-12):
        raise ValueError("Head trajectory exceeds the +22 degree J6 site planning cap")
    current_assembly = scene_metadata(data, BOARD_SIZE)
    if extrinsic:
        current_assembly["arms"]["right"]["T_wrist_board_estimated"] = profile["T_wrist_board"]
        current_assembly["right_board_pose_source"] = "effective fit to measured head-image corners and arm feedback"
    validate_assembly(current_assembly, source["assembly"])
    for eye, recorded in source["head_cameras"].items():
        position, rotation = camera_pose(data, eye)
        np.testing.assert_allclose(position, recorded["position_base_m"], atol=1e-9)
        np.testing.assert_allclose(
            rotation, recorded["rotation_base_from_optical"], atol=1e-9
        )
    full_joints = joints(urdf)
    bridge, torques = validate_arm_config(config_path, sdk_root, full_joints, ARM_GROUP_NAMES)
    apply_site_limits(checks)
    verification = verify_path(source["segments"], checks)
    if extrinsic:
        from sim.Head_calibration.head_extrinsic_motion import motion_excitation
        from sim.Head_calibration.plan_head_camera_motion import transform

        wrist_poses = []
        for capture in source["captures"]:
            if checks.capture(capture["qpos"]) is None:
                raise ValueError("Extrinsic capture failed visibility/quality checks")
            wrist = np.linalg.solve(transform(data, "body_face"), transform(data, "r_wrist"))
            np.testing.assert_allclose(wrist, capture["T_body_face_r_wrist"], atol=1e-10)
            if capture["use"] == "fit":
                wrist_poses.append(wrist)
        verification["extrinsic_excitation"] = motion_excitation(wrist_poses)
        if not verification["extrinsic_excitation"]["multi_axis_excitation_passed"]:
            raise ValueError("Extrinsic fitting poses lack multi-axis excitation")
    limits = np.array([
        [float(full_joints[name].find("limit").get(bound)) for bound in ("lower", "upper")]
        for name in ARM_NAMES
    ])
    right_j6 = ARM_NAMES.index("arm_j6_r")
    limits[right_j6, 1] = min(limits[right_j6, 1], RIGHT_J6_UPPER_RAD)
    segments = []
    ids = []
    for origin, target, raw in zip(
        motion.origins, motion.targets, motion.segments, strict=True
    ):
        capture = raw["capture"]
        if capture is not None:
            if capture["id"] in ids or capture["use"] not in ("fit", "validation"):
                raise ValueError(
                    "Capture identifiers must be unique and correctly typed"
                )
            np.testing.assert_allclose(
                vector(capture["qpos"], 7, "capture qpos"), target, atol=1e-10
            )
            ids.append(capture["id"])
            capture = {
                **{k: capture[k] for k in ("id", "index", "use")},
                "gripper_frame": "r_wrist",
            }
        segments.append(
            Segment(
                np.r_[np.zeros(7), origin],
                np.r_[np.zeros(7), target],
                raw["move_s"] / speed,
                CAPTURE_DWELL_S if capture else raw["hold_s"],
                "right",
                capture,
                ARM_NAMES,
            )
        )
    if len(ids) <= 30 or ids != [c["id"] for c in source["captures"]]:
        raise ValueError("Require >30 captures matching the source capture sequence")
    return HeadPlan(
        tuple(segments),
        waist,
        vector(limits[:, 0], 14, "lower limits"),
        vector(limits[:, 1], 14, "upper limits"),
        torques,
        source_path,
        config_path,
        urdf,
        speed,
        {
            "source": digest(source_path),
            "config": digest(config_path),
            "urdf": digest(urdf),
            "bridge": digest(bridge),
            "scene": source["scene_sha256"],
        },
        source["assembly"]["board"],
        bridge,
        verification,
        source["assembly"],
        source["camera_assumptions"],
        calibration_task=source.get("calibration_task", "head_intrinsic_and_extrinsic"),
        planning_profile=profile,
    )


def build_head_homing_scene(profile=None):
    """Use both articulated arms and the same solid hand/holder geometry."""
    import mujoco
    from sim.Head_calibration.view_end_board_setup import build_scene

    spec, _, _ = build_scene()
    if profile is not None:
        from sim.Head_calibration.aligned_head_scene import build_scene as build_aligned_scene

        aligned, _, _ = build_aligned_scene(profile)
        source_bodies = {b.name: b for b in aligned.bodies}
        source_geoms = {g.name: g for g in aligned.geoms}
        for body in spec.bodies:
            if body.name == "right_calibration_board":
                body.pos[:] = source_bodies[body.name].pos
                body.quat[:] = source_bodies[body.name].quat
        for geom in spec.geoms:
            if geom.name.startswith("right_bracket_arm_"):
                source = source_geoms[geom.name]
                geom.pos[:] = source.pos
                geom.quat[:] = source.quat
                geom.size[:] = source.size
    for geom in spec.geoms:
        marker = "camera_link" in geom.parent.name
        if marker:
            geom.group = 4
        geom.contype = geom.conaffinity = int(not marker and "_square_" not in geom.name)
    model = spec.compile()
    if tuple(model.joint(i).name for i in range(model.njnt)) != ARM_NAMES:
        raise ValueError("Startup scene must contain only the fourteen arm joints")
    data = mujoco.MjData(model)
    mujoco.mj_fwdPosition(model, data)
    return spec, model, data


def preflight_head_homing(plan, segment, output):
    """Check both measured arms returning together while firmware Hold is active."""
    import mujoco
    from sim.Head_calibration.plan_head_camera_motion import scene_xml

    if (
        digest(plan.urdf_path) != plan.fingerprints["urdf"]
        or digest(plan.source_path) != plan.fingerprints["source"]
    ):
        raise ValueError("Model or trajectory changed after validation")
    if segment.joint_names != ARM_NAMES or np.any(segment.target != 0):
        raise ValueError("Startup must return both arms to pose2 zero")
    spec, model, data = build_head_homing_scene(plan.planning_profile)
    baseline = {}
    for contact in data.contact:
        key = tuple(sorted(contact.geom))
        baseline[key] = min(baseline.get(key, 0), float(contact.dist))
    lower = np.maximum(model.jnt_range[:, 0] + 0.04, plan.lower)
    upper = np.minimum(model.jnt_range[:, 1] - 0.04, plan.upper)
    delta = segment.target - segment.origin
    samples = max(2, int(np.ceil(np.max(np.abs(delta)) / 0.01)) + 1)
    report = {
        "passed": True,
        "joint_names": ARM_NAMES,
        "controlled_groups": list(ARM_GROUP_NAMES),
        "origin_rad": segment.origin.tolist(),
        "target_rad": segment.target.tolist(),
        "move_s": segment.move_s,
        "samples": samples,
        "interpolation": "quintic_smoothstep",
        "max_joint_sample_step_rad": float(np.max(np.abs(delta)) / (samples - 1)),
        "left_arm_after_homing": "active pose2 zero hold during right-arm calibration",
        "waist_pose2_assumed_locked": True,
        "waist_controlled": False,
        "hands_and_both_holders_included": True,
        "continuous_collision_proof": False,
        "baseline_overlaps": [
            {"geom_ids": list(map(int, pair)), "depth_m": depth}
            for pair, depth in baseline.items()
        ],
    }
    for u in np.linspace(0, 1, samples):
        q = segment.origin + u * delta
        if not np.isfinite(q).all() or np.any(q < lower) or np.any(q > upper):
            report.update(passed=False, failure="joint_limits", rejected_at_fraction=float(u))
            break
        data.qpos[:] = q
        mujoco.mj_fwdPosition(model, data)
        for contact in data.contact:
            key = tuple(sorted(contact.geom))
            allowed = baseline[key] - 0.0005 if key in baseline else -1e-5
            if contact.dist < allowed:
                report.update(
                    passed=False, failure="collision", rejected_at_fraction=float(u),
                    collision_geom_ids=list(map(int, key)), distance_m=float(contact.dist),
                )
                break
        if not report["passed"]:
            break
    (output / "startup_homing.json").write_text(json.dumps(report, indent=2) + "\n")
    (output / "runtime_scene.xml").write_text(scene_xml(spec))
    if not report["passed"]:
        raise RuntimeError(
            "Dual-arm startup return failed geometry checks; firmware Hold retained"
        )
    return report
