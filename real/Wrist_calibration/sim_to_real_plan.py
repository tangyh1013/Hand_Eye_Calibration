"""Pure offline conversion of the wrist simulation plan to SDK joint commands."""

from dataclasses import dataclass, replace
import hashlib
import json
from pathlib import Path
import sys
import xml.etree.ElementTree as ET

import numpy as np
import yaml

# Share the renderer-independent geometry contract with the simulation planner.
sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "sim/Wrist_calibration"))
from camera_geometry import (  # noqa: E402
    GEOMETRY_REVISION,
    LENS_POSITION,
    OPTICAL_TO_HOUSING,
    VIEW_CONSTRAINTS,
    require_board_facing,
    validate_manifest,
)

ARM_NAMES = tuple(f"arm_j{i}_{side}" for side in ("l", "r") for i in range(1, 8))
WAIST_NAMES = ("waist_joint1", "waist_joint2", "waist_joint3", "body_face_joint")
ARM_GROUP_NAMES = {
    "left_arm": ARM_NAMES[:7],
    "right_arm": ARM_NAMES[7:],
}
STARTUP_DRIVE_STABLE_S = 2.0
HOME_POSITION_TOLERANCE = 0.03
SETTLED_POSITION_TOLERANCE = float(np.deg2rad(20.0))
MAX_VELOCITY = 0.35
MAX_ACCELERATION = 0.6


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def sdk_urdf_path(source_urdf, sdk_root):
    """Rebase exported model paths onto the SDK used for this run."""
    path = Path(source_urdf)
    if path.is_absolute():
        descriptor = Path("src/stark_sdk_py/descriptor")
        _, separator, relative = path.as_posix().partition(f"/{descriptor}/")
        if not separator:
            raise ValueError("source_urdf must be inside the SDK descriptor directory")
        path = descriptor / relative
    return (Path(sdk_root) / path).resolve()


def vector(values, size, label):
    raw = np.asarray(values)
    if (
        raw.shape != (size,)
        or raw.dtype.kind not in "iuf"
        or not np.isfinite(raw).all()
        or any(
            isinstance(v, (bool, np.bool_))
            for v in np.asarray(values, dtype=object).flat
        )
    ):
        raise ValueError(f"{label} requires {size} finite numbers")
    result = np.array(raw, dtype=float, copy=True)
    result.setflags(write=False)
    return result


def number(value, label, minimum=0.0, strict=False):
    if isinstance(value, bool) or not isinstance(value, (float, int)):
        raise ValueError(f"{label} must be a number")
    if not np.isfinite(value) or value < minimum or (strict and value == minimum):
        raise ValueError(f"Invalid {label}: {value}")
    return float(value)


def joints(path):
    return {j.attrib["name"]: j for j in ET.parse(path).getroot().findall("joint")}


class GripperKinematics:
    """URDF forward kinematics in base_link, evaluated outside control callbacks."""

    def __init__(self, path):
        from scipy.spatial.transform import Rotation

        self.rotation = Rotation
        self.by_child = {}
        for joint in joints(path).values():
            origin = joint.find("origin")
            xyz = (
                np.fromstring(origin.get("xyz", "0 0 0"), sep=" ")
                if origin is not None
                else np.zeros(3)
            )
            rpy = (
                np.fromstring(origin.get("rpy", "0 0 0"), sep=" ")
                if origin is not None
                else np.zeros(3)
            )
            transform = np.eye(4)
            transform[:3, :3] = Rotation.from_euler("xyz", rpy).as_matrix()
            transform[:3, 3] = xyz
            axis = joint.find("axis")
            self.by_child[joint.find("child").get("link")] = (
                joint.get("name"),
                joint.get("type"),
                joint.find("parent").get("link"),
                transform,
                np.fromstring(axis.get("xyz"), sep=" ")
                if axis is not None
                else np.zeros(3),
            )

    def transform(self, frame, positions):
        chain = []
        while frame != "base_link":
            joint = self.by_child[frame]
            chain.append(joint)
            frame = joint[2]
        result = np.eye(4)
        for name, kind, _, origin, axis in reversed(chain):
            motion = np.eye(4)
            angle = positions.get(name, 0.0)
            if kind in ("revolute", "continuous"):
                motion[:3, :3] = self.rotation.from_rotvec(axis * angle).as_matrix()
            elif kind == "prismatic":
                motion[:3, 3] = axis * angle
            elif kind != "fixed":
                raise ValueError(f"Unsupported joint type: {kind}")
            result = result @ origin @ motion
        return result


@dataclass(frozen=True)
class Segment:
    origin: np.ndarray
    target: np.ndarray
    move_s: float
    hold_s: float
    side: str
    capture: dict | None
    joint_names: tuple[str, ...] = ARM_NAMES

    def __post_init__(self):
        if tuple(self.joint_names) not in (ARM_NAMES, ARM_GROUP_NAMES["right_arm"]):
            raise ValueError("Segment must name both arms or exactly the right arm")
        object.__setattr__(self, "origin", vector(self.origin, len(self.joint_names), "segment origin"))
        object.__setattr__(self, "target", vector(self.target, len(self.joint_names), "segment target"))
        object.__setattr__(self, "move_s", number(self.move_s, "move_s", strict=True))
        object.__setattr__(self, "hold_s", number(self.hold_s, "hold_s"))

    def sample(self, elapsed):
        u = np.clip(elapsed / self.move_s, 0.0, 1.0)
        delta = self.target - self.origin
        q = self.origin + delta * (u**3 * (10 + u * (-15 + 6 * u)))
        dq = delta * (30 * u**2 * (1 - u) ** 2 / self.move_s)
        ddq = delta * (60 * u * (1 - u) * (1 - 2 * u) / self.move_s**2)
        return q, dq, ddq


@dataclass(frozen=True)
class Plan:
    segments: tuple[Segment, ...]
    waist: np.ndarray
    lower: np.ndarray
    upper: np.ndarray
    torque_limits: dict
    source_path: Path
    config_path: Path
    urdf_path: Path
    speed: float
    fingerprints: dict
    board: dict
    bridge_path: Path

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


def prepare_homing(plan, observed_q):
    """Time a measured-pose return using the calibration speed/acceleration caps."""
    segment = Segment(observed_q, np.zeros(len(plan.joint_names)), 2.0, 1.0, "alignment", None, plan.joint_names)
    for q in (segment.origin, segment.target):
        if np.any(q < plan.lower) or np.any(q > plan.upper):
            raise ValueError("Homing endpoint exceeds model joint limits")
    travel = float(np.max(np.abs(segment.target - segment.origin)))
    duration = max(
        segment.move_s,
        1.875 * travel / (plan.max_velocity * plan.speed),
        np.sqrt(10 / np.sqrt(3) * travel / (plan.max_acceleration * plan.speed**2)),
    )
    return replace(segment, move_s=float(duration))


def validate_arm_config(config_path, sdk_root, full_joints, group_names=ARM_GROUP_NAMES):
    """Validate exactly the declared controllers, bridge ranges and SDK limits."""
    config = json.loads(config_path.read_text())["controllers"]
    if set(config) != set(group_names):
        raise ValueError(f"Only {' and '.join(group_names)} controllers are permitted")
    bridge_paths = {
        (config_path.parent / c["dds_bridge_busi"]).resolve() for c in config.values()
    }
    if len(bridge_paths) != 1:
        raise ValueError("Controlled arms must use one scoped bridge configuration")
    bridge_path = bridge_paths.pop()
    bridge = yaml.safe_load(bridge_path.read_text())
    pc = bridge["pc_bridge"]
    motor_slots = {"left_arm": (2, 12, 7), "right_arm": (3, 19, 7)}
    expected_slots = sorted((name, *motor_slots[name]) for name in group_names)
    slots = [
        (s["name"], s["shm_slot_index"], s["global_start_idx"], s["dof"])
        for s in pc["slots"]
    ]
    if sorted(slots) != expected_slots:
        raise ValueError(
            "Bridge slots must exactly match the controlled arm scope; no other hold slot"
        )
    if not all(
        pc.get(k) is True
        for k in (
            "enable_control_state_api",
            "hold_on_exit",
            "stop_on_parent_exit",
            "publish_only_after_first_state",
        )
    ):
        raise ValueError(
            "SDK Hold/feedback/parent-exit protections must remain enabled"
        )
    torque_limits = {}
    for group, group_names in group_names.items():
        entry = config[group]
        if entry["type"] != "advanced_arm" or entry["control_fps"] != 200:
            raise ValueError(f"{group}: expected a 200 Hz advanced controller")
        split_joints = joints(sdk_root / entry["urdf_path"])
        active_names = {
            name for name, j in split_joints.items() if j.get("type") != "fixed"
        }
        if active_names != set(group_names):
            raise ValueError(f"{group}: split model joint identities do not match")
        for name in group_names:
            for tag in ("origin", "axis", "limit"):
                if (
                    split_joints[name].find(tag).attrib
                    != full_joints[name].find(tag).attrib
                ):
                    raise ValueError(f"{name}: split/full model {tag} differs")
        # Motor peak/rated protection uses the specified SDK limits. The URDF
        # effort remains model data; it is not a second cap on these settings.
        peak = vector(
            entry["torque_max_limit"], len(group_names), f"{group}.peak torque"
        )
        rated = vector(
            entry["torque_rated_limit"], len(group_names), f"{group}.rated torque"
        )
        sdk_peak = np.array([67, 67, 67, 24, 19, 19, 19])
        sdk_rated = np.array([48, 48, 48, 9.5, 7.7, 7.7, 7.7])
        if (
            np.any(peak <= 0)
            or np.any(peak > sdk_peak)
            or np.any(rated <= 0)
            or np.any(rated > np.minimum(peak, sdk_rated))
        ):
            raise ValueError(f"{group}: torque limits exceed the SDK peak/rated bounds")
        torque_limits[group] = peak
        for field in ("kp_default", "kd_default"):
            if np.any(vector(entry[field], len(group_names), f"{group}.{field}") < 0):
                raise ValueError(f"{group}: gains must be nonnegative")
        initial = vector(
            entry["initial_positions"], len(group_names), f"{group}.initial_positions"
        )
        if not np.array_equal(initial, np.zeros(7)):
            raise ValueError(
                f"{group}: configuration entry pose differs from the simulation"
            )
        if entry.get("network_interface", ""):
            raise ValueError(
                f"{group}: leave network_interface empty to use the explicit CLI interface"
            )

    return bridge_path, torque_limits


def prepare_plan(source_path, config_path, sdk_root, *, side="both", speed=0.5):
    source_path, config_path, sdk_root = map(Path, (source_path, config_path, sdk_root))
    speed = number(speed, "speed", strict=True)
    if speed > 1 or side not in ("left", "right", "both"):
        raise ValueError("speed must be in (0, 1] and side must be left/right/both")
    source = json.loads(source_path.read_text())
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
