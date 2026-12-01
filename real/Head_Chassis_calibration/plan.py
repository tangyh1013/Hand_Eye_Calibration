"""Validated, portable waist targets; no simulation or hardware imports."""

from dataclasses import dataclass, replace
from importlib.util import find_spec
import json
from pathlib import Path

import numpy as np
import yaml

from real.common.motion import Segment, WAIST_NAMES, digest, joints, number, vector
from real.common.paths import PROJECT_ROOT

SDK_ROOT = Path(find_spec("stark_sdk_py").origin).resolve().parents[2]
DEFAULT_PLAN = (
    PROJECT_ROOT
    / "plans/Head_Chassis_calibration/waist_joint_extrinsics/trajectory.json"
)
FULL_URDF = "src/stark_sdk_py/descriptor/es1_v2_wujibeta2_wristcam_urdf/urdf/scout_w1_wujihand2_wristcam_1022.urdf"
SDK_CONFIG = "example/cfg/sw1v2_base_waist_control_config.json"
CAMERA_IDS = (
    "head_forward_left",
    "head_forward_right",
    "chassis_left",
    "chassis_right",
)
HOME = np.array([0.6, -0.7, 0.0, 0.0])
CAPTURE_TOLERANCE = 0.01
FIXED_JOINT_TOLERANCE = 0.005


def export_simulation(source, destination=DEFAULT_PLAN):
    source, destination = Path(source), Path(destination)
    data = json.loads(source.read_text())
    verified = json.loads((source.parent / "validation_summary.json").read_text())
    if (
        data["format"] != "sw1_fixed_base_head_chassis_v1"
        or data["simulation_only"] is not True
    ):
        raise ValueError("Expected a fixed-base head/chassis simulation plan")
    if not (
        verified["all_images_detected_88_corners"]
        and verified["all_images_match_large_board"]
    ):
        raise ValueError("Run simulation image validation before exporting")
    if digest(source.parent / data["scene"]) != data["scene_sha256"]:
        raise ValueError("Simulation scene checksum changed")
    frames = [
        json.loads(s) for s in (source.parent / "frames.jsonl").read_text().splitlines()
    ]
    if len(frames) != len(data["captures"]):
        raise ValueError("Simulation capture count mismatch")
    for frame, capture in zip(frames, data["captures"], strict=True):
        if frame["capture_id"] != capture["id"] or frame["split"] != capture["split"]:
            raise ValueError("Simulation capture identity mismatch")
        np.testing.assert_array_equal(
            frame["state"]["waist_position_rad"], [0.6, *capture["metrics"]["q"]]
        )
    result = {
        key: data[key]
        for key in (
            "joint_names",
            "home_absolute_rad",
            "fixed_joints",
            "board",
            "camera_names",
            "image_size",
            "motion_limits",
            "segments",
            "urdf_sha256",
            "geometry_validation",
        )
    }
    result.update(
        format="sw1_head_chassis_collection_plan_v1",
        source_simulation_sha256=digest(source),
        source_scene_sha256=data["scene_sha256"],
        simulation_image_validation=verified,
        captures=[{"id": c["id"], "use": c["split"]} for c in data["captures"]],
        source_urdf=FULL_URDF,
    )
    destination.parent.mkdir(parents=True, exist_ok=True)
    destination.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")
    destination.with_suffix(".sha256").write_text(digest(destination) + "\n")
    return destination


@dataclass(frozen=True)
class WaistPlan:
    segments: tuple
    lower: np.ndarray
    upper: np.ndarray
    torque_limits: dict
    source_path: Path
    urdf_path: Path
    config_path: Path
    config: dict
    bridge_path: Path
    fingerprints: dict
    board: dict
    speed: float
    fixed_first_joint: float = 0.6
    capture_reference_frame: str = "waist_link1"

    @property
    def groups(self):
        return {"waist": WAIST_NAMES}

    @property
    def joint_names(self):
        return WAIST_NAMES

    @property
    def waist(self):
        return HOME

    @property
    def capture_position_tolerance(self):
        return CAPTURE_TOLERANCE

    def from_observed_start(self, q):
        q = vector(q, 4, "initial measured waist")
        if np.max(np.abs(q - HOME)) > 0.03 or abs(q[0] - 0.6) > FIXED_JOINT_TOLERANCE:
            raise ValueError(
                "Start in pose2: waist [0.6,-0.7,0,0]; joint1 must already be within 0.005 rad. No arbitrary-pose homing is performed."
            )
        segments = []
        for i, s in enumerate(self.segments):
            start = s.origin.copy()
            target = s.target.copy()
            start[0] = target[0] = q[0]
            if i == 0:
                start = q
            delta = float(np.max(np.abs(target - start)))
            duration = max(
                s.move_s,
                1.875 * delta / (0.15 * self.speed),
                np.sqrt(5.773502692 * delta / (0.30 * self.speed**2)),
            )
            segments.append(replace(s, origin=start, target=target, move_s=duration))
        return replace(self, segments=tuple(segments), fixed_first_joint=float(q[0]))

    def export(self):
        return {
            "format": "sw1_head_chassis_real_replay_v1",
            "joint_names": list(WAIST_NAMES),
            "controlled_groups": ["waist"],
            "moving_joint_names": list(WAIST_NAMES[1:]),
            "waist_joint1_hold_rad": self.fixed_first_joint,
            "speed": self.speed,
            "capture_count": sum(s.capture is not None for s in self.segments),
            "nominal_duration_s": sum(s.move_s + s.hold_s for s in self.segments),
            "capture_after_stable_s": 1.0,
            "stable_dwell_s": 2.0,
            "board": self.board,
            "source_fingerprints": self.fingerprints,
            "segments": [
                {
                    "start_q_rad": s.origin.tolist(),
                    "target_q_rad": s.target.tolist(),
                    "move_s": s.move_s,
                    "hold_s": s.hold_s,
                    "capture": s.capture,
                }
                for s in self.segments
            ],
        }


def prepare_plan(source_path=DEFAULT_PLAN, sdk_root=SDK_ROOT, *, speed=0.5):
    speed = number(speed, "speed", strict=True)
    if speed > 1:
        raise ValueError("speed must be in (0,1]")
    sdk_root = Path(sdk_root).resolve()
    source_path = Path(source_path).resolve()
    if source_path.with_suffix(".sha256").read_text().strip() != digest(source_path):
        raise ValueError(
            "Trajectory checksum changed; export a validated simulation plan again"
        )
    source = json.loads(source_path.read_text())
    if source.get("format") != "sw1_head_chassis_collection_plan_v1":
        raise ValueError("Wrong trajectory format")
    if (
        source["joint_names"] != list(WAIST_NAMES[1:])
        or source["home_absolute_rad"] != HOME[1:].tolist()
    ):
        raise ValueError("Unexpected moving joints or home pose")
    if source["fixed_joints"] != {
        "waist_joint1": 0.6,
        "arms": "pose2",
        "base": "fixed, no free joint",
    }:
        raise ValueError("The base, first waist joint and arms must remain fixed")
    if source["camera_names"] != list(CAMERA_IDS) or source["image_size"] != [
        1632,
        1264,
    ]:
        raise ValueError("Camera plan mismatch")
    urdf = sdk_root / source["source_urdf"]
    if digest(urdf) != source["urdf_sha256"]:
        raise ValueError("URDF differs from the validated simulation; replan first")
    config_path = sdk_root / SDK_CONFIG
    settings = json.loads(config_path.read_text())["controllers"]["waist"]
    if settings["type"] != "advanced_waist" or settings["control_fps"] != 200:
        raise ValueError("Expected SDK 200 Hz advanced_waist")
    split = sdk_root / settings["urdf_path"]
    full_joints, split_joints = joints(urdf), joints(split)
    if {n for n, j in split_joints.items() if j.get("type") != "fixed"} != set(
        WAIST_NAMES
    ):
        raise ValueError("Waist controller joint order/model mismatch")
    for name in WAIST_NAMES:
        for tag in ("parent", "child", "origin", "axis", "limit"):
            if (
                full_joints[name].find(tag).attrib
                != split_joints[name].find(tag).attrib
            ):
                raise ValueError(f"{name}: SDK split/full {tag} mismatch")
    peak = vector(settings["torque_max_limit"], 4, "waist peak torque")
    rated = vector(settings["torque_rated_limit"], 4, "waist rated torque")
    if (
        np.any(peak <= 0)
        or np.any(peak > [194, 194, 102, 102])
        or np.any(rated <= 0)
        or np.any(rated > np.minimum(peak, [83, 83, 49, 49]))
    ):
        raise ValueError("Waist torque configuration exceeds SDK limits")
    bridge = sdk_root / settings.get(
        "dds_bridge_busi", "src/stark_sdk_py/control/dds_bridge/conf/busi.yaml"
    )
    bridge_config = yaml.safe_load(bridge.read_text())["pc_bridge"]
    if not all(
        bridge_config[k]
        for k in (
            "enable_control_state_api",
            "hold_on_exit",
            "stop_on_parent_exit",
            "publish_only_after_first_state",
        )
    ):
        raise ValueError("SDK Hold/feedback/parent-exit gates must remain enabled")
    slot = next(s for s in bridge_config["slots"] if s["name"] == "waist")
    if (slot["shm_slot_index"], slot["global_start_idx"], slot["dof"]) != (1, 8, 4):
        raise ValueError("SDK waist motor mapping changed")
    limits = np.array(
        [
            [float(full_joints[n].find("limit").get(k)) for k in ("lower", "upper")]
            for n in WAIST_NAMES
        ]
    )
    lower, upper = (
        vector(limits[:, 0] + 0.04, 4, "lower"),
        vector(limits[:, 1] - 0.04, 4, "upper"),
    )
    captures = {c["id"]: c for c in source["captures"]}
    if len(captures) != len(source["captures"]) or len(captures) < 32:
        raise ValueError("Need distinct capture IDs and at least 32 stops")
    segments = []
    previous = HOME
    seen = []
    for raw in source["segments"]:
        start = vector([0.6, *raw["start_q_rad"]], 4, "start")
        target = vector([0.6, *raw["target_q_rad"]], 4, "target")
        if not np.array_equal(start, previous):
            raise ValueError("Discontinuous trajectory")
        if np.any(target < lower) or np.any(target > upper):
            raise ValueError("Target violates URDF margin")
        if np.any(target[1:] < [-1.10, -0.45, -0.50]) or np.any(
            target[1:] > [-0.35, 0.45, 0.50]
        ):
            raise ValueError("Target exceeds verified planning bounds")
        move = number(raw["move_s"], "move_s", strict=True)
        if (
            np.max(1.875 * np.abs(target - start) / move) > 0.15 + 1e-9
            or np.max(5.773502692 * np.abs(target - start) / move**2) > 0.30 + 1e-9
        ):
            raise ValueError("Trajectory exceeds verified speed/acceleration limits")
        capture = None
        if raw["capture_id"] is not None:
            cid = raw["capture_id"]
            capture = captures[cid]
            if capture["use"] not in ("fit", "validation") or raw["hold_s"] != 2.0:
                raise ValueError("Capture requires a two-second stable dwell")
            seen.append(cid)
        elif raw["hold_s"] != 0:
            raise ValueError("Unexpected non-capture hold")
        segments.append(
            Segment(
                start,
                target,
                move / speed,
                float(raw["hold_s"]),
                "waist",
                capture,
                WAIST_NAMES,
            )
        )
        previous = target
    if (
        set(seen) != set(captures)
        or len(seen) != len(captures)
        or not np.array_equal(previous, HOME)
    ):
        raise ValueError("Incomplete capture/return sequence")
    settings["urdf_path"] = str(split)
    settings["package_dirs"] = str(sdk_root / settings["package_dirs"])
    settings["network_interface"] = ""
    settings["initial_positions"] = HOME.tolist()
    settings["dds_bridge_busi"] = str(bridge)
    config = {"controllers": {"waist": settings}}
    fingerprints = {
        "source": digest(source_path),
        "urdf": digest(urdf),
        "split_urdf": digest(split),
        "sdk_config": digest(config_path),
        "bridge": digest(bridge),
    }
    return WaistPlan(
        tuple(segments),
        lower,
        upper,
        {"waist": peak},
        source_path,
        urdf,
        config_path,
        config,
        bridge,
        fingerprints,
        source["board"],
        speed,
    )


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(
        description="Install an image-validated simulation trajectory as a portable real input"
    )
    parser.add_argument("source", type=Path)
    parser.add_argument("--output", type=Path, default=DEFAULT_PLAN)
    args = parser.parse_args()
    print(export_simulation(args.source, args.output))
