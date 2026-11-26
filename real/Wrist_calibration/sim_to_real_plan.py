"""Offline conversion rules for wrist cameras observing a fixed board."""
from dataclasses import dataclass
import json
from pathlib import Path

import numpy as np
from real.common.motion import (
    ARM_NAMES, ARM_GROUP_NAMES, WAIST_NAMES, STARTUP_DRIVE_STABLE_S,
    HOME_POSITION_TOLERANCE, SETTLED_POSITION_TOLERANCE,
    MotionPlan, Segment, GripperKinematics, digest, sdk_urdf_path,
    vector, number, joints, validate_arm_config,
)
from sim.Wrist_calibration.camera_geometry import (
    GEOMETRY_REVISION, LENS_POSITION, OPTICAL_TO_HOUSING, VIEW_CONSTRAINTS,
    require_board_facing, validate_manifest,
)

MAX_VELOCITY = 0.35
MAX_ACCELERATION = 0.6


@dataclass(frozen=True)
class Plan(MotionPlan):
    @property
    def groups(self):
        return ARM_GROUP_NAMES

    @property
    def joint_names(self):
        return ARM_NAMES

    @property
    def capture_position_tolerance(self):
        return SETTLED_POSITION_TOLERANCE

    @property
    def max_velocity(self):
        return MAX_VELOCITY

    @property
    def max_acceleration(self):
        return MAX_ACCELERATION

    def export(self):
        return {
            "format": "sw1_wrist_sim_to_real_v2",
            "geometry_revision": GEOMETRY_REVISION,
            "execution_revision": "arms_only_assumed_locked_waist_v5_measured_start_homing",
            "view_constraints": VIEW_CONSTRAINTS,
            "hardware_validated": False,
            "source_simulation_only": True,
            "source_plan": str(self.source_path),
            "source_sha256": self.fingerprints["source"],
            "robot_config": str(self.config_path),
            "robot_config_sha256": self.fingerprints["config"],
            "source_urdf": str(self.urdf_path),
            "source_urdf_sha256": self.fingerprints["urdf"],
            "joint_names": ARM_NAMES,
            "assumed_fixed_waist_pose2_rad": self.waist.tolist(),
            "waist_feedback_used": False,
            "required_fixed_board": self.board,
            "controlled_groups": list(ARM_GROUP_NAMES),
            "read_only_groups": [],
            "read_only_inputs": ["body_imu"],
            "waist_support": "assumed mechanical self-lock at pose2; no waist control or feedback",
            "bridge_config_sha256": self.fingerprints["bridge"],
            "firmware_hold_scope": "SDK global Hold retained for startup/stop/exit",
            "speed": self.speed,
            "control_hz": 200,
            "interpolation": "quintic_smoothstep",
            "nominal_duration_s": sum(s.move_s + s.hold_s for s in self.segments),
            "startup_drive_stability_s": STARTUP_DRIVE_STABLE_S,
            "startup_homing": "preflighted quintic from measured arm positions to zero",
            "startup_homing_min_duration_s": 2.0,
            "startup_homing_max_velocity_rad_s": MAX_VELOCITY * self.speed,
            "startup_homing_max_acceleration_rad_s2": MAX_ACCELERATION * self.speed**2,
            "startup_settle_s": 1.0,
            "startup_home_position_tolerance_rad": HOME_POSITION_TOLERANCE,
            "capture_count": sum(s.capture is not None for s in self.segments),
            "capture_kind": "settled event with feedback, not a camera exposure",
            "settled_position_tolerance_rad": SETTLED_POSITION_TOLERANCE,
            "settling_velocity_source": "observed_position_difference_over_control_time",
            "segments": [
                {
                    "side": s.side,
                    "move_s": s.move_s,
                    "hold_s": s.hold_s,
                    "left_arm": s.target[:7].tolist(),
                    "right_arm": s.target[7:].tolist(),
                    "capture": s.capture,
                }
                for s in self.segments
            ],
        }


def prepare_plan(source_path, config_path, sdk_root, *, side="both", speed=0.5, _extrinsic=False):
    source_path, config_path, sdk_root = map(Path, (source_path, config_path, sdk_root))
    speed = number(speed, "speed", strict=True)
    if speed > 1 or side not in ("left", "right", "both"):
        raise ValueError("speed must be in (0, 1] and side must be left/right/both")
    source = json.loads(source_path.read_text())
    if source.get("calibration_task") == "wrist_extrinsic_only" and not _extrinsic:
        raise ValueError("Use wrist_extrinsic_capture.py for the native extrinsic collection plan")
    validate_manifest(source)
    if (
        source.get("format") != "sw1_wrist_calibration_preview_v1"
        or source.get("simulation_only") is not True
    ):
        raise ValueError("Expected the original simulation-only calibration plan")
    if source.get("interpolation") != "quintic_smoothstep":
        raise ValueError("Only the validated quintic simulation path is supported")
    urdf = sdk_urdf_path(source["source_urdf"], sdk_root)
    pose_config = sdk_root / "example/cfg/sw1_pose_sequence_demo.json"
    if (
        digest(urdf) != source["source_urdf_sha256"]
        or digest(pose_config) != source["pose_config_sha256"]
    ):
        raise ValueError("Simulation model or pose2 configuration has changed")
    full_joints = joints(urdf)
    names = source["joint_names"]
    if len(names) != 14 or set(names) != set(ARM_NAMES):
        raise ValueError("Simulation must contain exactly the 14 named arm joints")
    order = [names.index(name) for name in ARM_NAMES]
    origin = vector(source["initial_qpos"], 14, "initial_qpos")[order]
    if np.any(origin != 0):
        raise ValueError("The verified entry posture requires zero arm joints")
    waist = vector(source["fixed_waist_pose2_rad"], 4, "pose2")
    if not np.array_equal(waist, [0.6, -0.7, 0, 0]):
        raise ValueError("The fixed waist must match the planned pose2")

    bridge_path, torque_limits = validate_arm_config(config_path, sdk_root, full_joints)

    lower = np.array(
        [float(full_joints[n].find("limit").get("lower")) for n in ARM_NAMES]
    )
    upper = np.array(
        [float(full_joints[n].find("limit").get("upper")) for n in ARM_NAMES]
    )
    segments = []
    capture_ids = set()
    for i, raw in enumerate(source["segments"]):
        target = vector(raw["target_qpos"], 14, f"segment {i}")[order]
        if np.any(target < lower) or np.any(target > upper):
            raise ValueError(f"Segment {i} exceeds joint limits")
        move_s = number(raw["move_s"], "move_s", strict=True)
        hold_s = number(raw["hold_s"], "hold_s")
        delta = np.abs(target - origin)
        if (
            np.max(1.875 * delta / move_s) > MAX_VELOCITY + 1e-9
            or np.max(10 / np.sqrt(3) * delta / move_s**2) > MAX_ACCELERATION + 1e-9
        ):
            raise ValueError(
                f"Segment {i} exceeds the verified speed/acceleration limits"
            )
        moving_side = raw["side"]
        if moving_side not in ("left", "right"):
            raise ValueError("Unknown arm side")
        inactive = slice(7, 14) if moving_side == "left" else slice(0, 7)
        if np.any(target[inactive] != 0) or np.any(origin[inactive] != 0):
            raise ValueError(
                "Only one arm may move; the opposite arm must remain at pose2"
            )
        capture = raw["capture"]
        if capture:
            if capture["id"] in capture_ids or hold_s < 1:
                raise ValueError(
                    "Capture IDs must be unique and holds at least one second"
                )
            capture_ids.add(capture["id"])
            expected_frame = "arm_link7_" + ("l" if moving_side == "left" else "r")
            if capture["gripper_frame"] != expected_frame or capture["use"] not in (
                "fit",
                "validation",
            ):
                raise ValueError("Capture frame/use does not match its arm")
            capture = {k: capture[k] for k in ("id", "index", "use", "gripper_frame")}
        if side in ("both", moving_side):
            segments.append(
                Segment(
                    vector(origin, 14, "origin"),
                    vector(target, 14, "target"),
                    move_s / speed,
                    hold_s,
                    moving_side,
                    capture,
                )
            )
        origin = target
    if (
        not segments
        or np.any(segments[0].origin != 0)
        or np.any(segments[-1].target != 0)
    ):
        raise ValueError("The selected trajectory must start and finish at pose2")
    for selected_side in ("left", "right") if side == "both" else (side,):
        if (
            sum(s.side == selected_side and s.capture is not None for s in segments)
            <= 30
        ):
            raise ValueError(
                f"{selected_side}: calibration requires more than 30 capture stops"
            )
    # Recompute viewing directions from joint commands, never trust saved optical
    # transforms or a claimed validation result. This rejects stale downward paths.
    fk = GripperKinematics(urdf)
    board_center = vector(source["board"]["center_base_m"], 3, "board center")
    positions = dict(zip(WAIST_NAMES, waist, strict=True))
    for segment in segments:
        delta = segment.target - segment.origin
        count = max(2, int(np.ceil(np.abs(delta).max() / 0.015)) + 1)
        for fraction in np.linspace(0, 1, count):
            positions.update(
                zip(ARM_NAMES, segment.origin + fraction * delta, strict=True)
            )
            housing = fk.transform(f"wrist_camera_{segment.side[0]}_link", positions)
            rotation = housing[:3, :3]
            optical_position = housing[:3, 3] + rotation @ LENS_POSITION[segment.side]
            require_board_facing(
                optical_position, rotation @ OPTICAL_TO_HOUSING, board_center
            )
    fingerprints = {
        "source": digest(source_path),
        "config": digest(config_path),
        "urdf": digest(urdf),
        "bridge": digest(bridge_path),
    }
    return Plan(
        tuple(segments),
        waist,
        lower,
        upper,
        torque_limits,
        source_path.resolve(),
        config_path.resolve(),
        urdf,
        speed,
        fingerprints,
        source["board"],
        bridge_path,
    )
