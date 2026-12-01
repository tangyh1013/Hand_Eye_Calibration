"""Validated motion data, arm configuration and kinematics shared by calibration tasks."""

from dataclasses import dataclass, replace
import hashlib
import json
from pathlib import Path
import xml.etree.ElementTree as ET

import numpy as np
import yaml

ARM_NAMES = tuple(f"arm_j{i}_{side}" for side in ("l", "r") for i in range(1, 8))
WAIST_NAMES = ("waist_joint1", "waist_joint2", "waist_joint3", "body_face_joint")
ARM_GROUP_NAMES = {
    "left_arm": ARM_NAMES[:7],
    "right_arm": ARM_NAMES[7:],
}
STARTUP_DRIVE_STABLE_S = 2.0
HOME_POSITION_TOLERANCE = 0.03
SETTLED_POSITION_TOLERANCE = float(np.deg2rad(20.0))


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
        if tuple(self.joint_names) not in (
            ARM_NAMES, ARM_GROUP_NAMES["right_arm"], WAIST_NAMES
        ):
            raise ValueError(
                "Segment must name both arms, exactly the right arm, or the four waist joints"
            )
        object.__setattr__(
            self, "origin", vector(self.origin, len(self.joint_names), "segment origin")
        )
        object.__setattr__(
            self, "target", vector(self.target, len(self.joint_names), "segment target")
        )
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
class MotionPlan:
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


def prepare_homing(plan, observed_q):
    """Time a measured-pose return using the calibration speed/acceleration caps."""
    segment = Segment(
        observed_q,
        np.zeros(len(plan.joint_names)),
        2.0,
        1.0,
        "alignment",
        None,
        plan.joint_names,
    )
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


def validate_arm_config(
    config_path, sdk_root, full_joints, group_names=ARM_GROUP_NAMES
):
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
