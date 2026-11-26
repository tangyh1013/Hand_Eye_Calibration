"""Convert the fixed-head / right-palm-board simulation to right-only commands."""

from dataclasses import dataclass
import json
from pathlib import Path

import numpy as np


from real.common.motion import (
    ARM_GROUP_NAMES,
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
    DEFAULT_TRAJECTORY, RIGHT_J6_UPPER_RAD, SITE_CONSTRAINTS, apply_site_limits,
)

RIGHT_NAMES = ARM_GROUP_NAMES["right_arm"]
CAPTURE_DWELL_S = 2.0
SIM_DIR = Path(__file__).resolve().parents[2] / "sim/Head_calibration"
SIM_PLAN = DEFAULT_TRAJECTORY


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

    @property
    def groups(self):
        return {"right_arm": RIGHT_NAMES}

    @property
    def joint_names(self):
        return RIGHT_NAMES

    @property
    def capture_position_tolerance(self):
        return HOME_POSITION_TOLERANCE

    @property
    def max_velocity(self):
        return 0.30

    @property
    def max_acceleration(self):
        return 0.50

    def export(self):
        return {
            "format": "sw1_head_camera_right_arm_real_v1",
            "hardware_validated": False,
            "source_plan": str(self.source_path),
            "source_fingerprints": self.fingerprints,
            "joint_names": self.joint_names,
            "controlled_groups": ["right_arm"],
            "read_only_inputs": ["body_imu", "left_arm_positions"],
            "required_fixed_left_arm_q_rad": [0.0] * 7,
            "assumed_fixed_waist_pose2_rad": self.waist.tolist(),
            "waist_feedback_used": False,
            "firmware_hold_scope": "SDK global Hold retained for startup/stop/exit",
            "assembly": self.assembly,
            "camera_assumptions": self.camera_assumptions,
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
            "capture_kind": "stable two-second window and feedback event; no camera exposure command",
            "nominal_duration_s": sum(s.move_s + s.hold_s for s in self.segments),
            "geometry_verification": self.geometry_verification,
            "segments": [
                {
                    "move_s": s.move_s,
                    "hold_s": s.hold_s,
                    "right_arm": s.target.tolist(),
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
    if source.get("format") != "sw1_right_arm_head_calibration_v1":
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
    _, model, data = build_scene()
    motion = HeadMotion(source_path, model)
    if np.any(motion.targets[:, 5] > RIGHT_J6_UPPER_RAD + 1e-12):
        raise ValueError("Head trajectory exceeds the +22 degree J6 site planning cap")
    current_assembly = scene_metadata(data, BOARD_SIZE)
    validate_assembly(current_assembly, source["assembly"])
    for eye, recorded in source["head_cameras"].items():
        position, rotation = camera_pose(data, eye)
        np.testing.assert_allclose(position, recorded["position_base_m"], atol=1e-9)
        np.testing.assert_allclose(
            rotation, recorded["rotation_base_from_optical"], atol=1e-9
        )
    bridge, torques = validate_arm_config(
        config_path, sdk_root, joints(urdf), {"right_arm": RIGHT_NAMES}
    )
    checks = SceneChecks(model, data)
    apply_site_limits(checks)
    verification = verify_path(source["segments"], checks)
    upper = model.jnt_range[:, 1].copy()
    upper[5] = min(upper[5], RIGHT_J6_UPPER_RAD)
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
                origin,
                target,
                raw["move_s"] / speed,
                CAPTURE_DWELL_S if capture else raw["hold_s"],
                "right",
                capture,
                RIGHT_NAMES,
            )
        )
    if len(ids) <= 30 or ids != [c["id"] for c in source["captures"]]:
        raise ValueError("Require >30 captures matching the source capture sequence")
    return HeadPlan(
        tuple(segments),
        waist,
        vector(model.jnt_range[:, 0], 7, "lower limits"),
        vector(upper, 7, "upper limits"),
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
    )


def preflight_head_homing(plan, segment, output):
    """Check the measured right-arm-to-pose2 path while firmware Hold is active."""
    from sim.Head_calibration.head_camera_scene import build_scene
    from sim.Head_calibration.head_camera_motion import SceneChecks

    if (
        digest(plan.urdf_path) != plan.fingerprints["urdf"]
        or digest(plan.source_path) != plan.fingerprints["source"]
    ):
        raise ValueError("Model or trajectory changed after validation")
    spec, model, data = build_scene()
    checks = SceneChecks(model, data)
    apply_site_limits(checks)
    delta = segment.target - segment.origin
    samples = max(2, int(np.ceil(np.max(np.abs(delta)) / 0.01)) + 1)
    report = {
        "passed": True,
        "joint_names": RIGHT_NAMES,
        "origin_rad": segment.origin.tolist(),
        "target_rad": segment.target.tolist(),
        "move_s": segment.move_s,
        "samples": samples,
        "fixed_left_arm_q_rad": [0.0] * 7,
        "waist_pose2_assumed_locked": True,
    }
    for u in np.linspace(0, 1, samples):
        if not checks.collision_free(segment.origin + u * delta):
            report.update(passed=False, collision_at_fraction=float(u))
            break
    (output / "startup_homing.json").write_text(json.dumps(report, indent=2) + "\n")
    (output / "runtime_scene.xml").write_text(spec.to_xml())
    if not report["passed"]:
        raise RuntimeError(
            "Right-arm startup return failed geometry checks; firmware Hold retained"
        )
    return report
