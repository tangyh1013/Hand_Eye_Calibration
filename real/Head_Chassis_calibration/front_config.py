"""Local SDK configuration validation, with its original mechanical/Hold gates."""

import json
from pathlib import Path

import numpy as np
import yaml

from real.common.motion import WAIST_NAMES, joints, digest
from .front_plan import HOME, INPUT
from .plan import SDK_CONFIG

STEERS = (
    "left_front_steer_joint",
    "right_front_steer_joint",
    "left_rear_steer_joint",
    "right_rear_steer_joint",
)


def prepare(plan, sdk_root, output):
    sdk_root = Path(sdk_root)
    source = sdk_root / SDK_CONFIG
    config = json.loads(source.read_text())
    settings = config["controllers"]
    if set(settings) != {"mobile_base", "waist"}:
        raise ValueError("Register only base and waist")
    if (
        settings["waist"]["type"] != "advanced_waist"
        or settings["mobile_base"]["type"] != "mobile_base_post_process"
    ):
        raise ValueError("Use SDK protected waist and post-processed base controllers")
    if any(x["control_fps"] != 200 for x in settings.values()):
        raise ValueError("Expected shared 200 Hz loop")
    post = settings["mobile_base"]["post_process"]
    if not post["steer_latch_braking_enabled"] or not post["steer_align_enabled"]:
        raise ValueError("SDK steering safety gates disabled")
    if post["steer_mechanical_limit_deg"] > 150:
        raise ValueError("SDK steering limit enlarged")
    full = joints(plan.urdf)
    steer_model = joints(sdk_root / settings["mobile_base"]["urdf_path"])
    waist_model = joints(sdk_root / settings["waist"]["urdf_path"])
    for names, other in ((WAIST_NAMES, waist_model), (STEERS, steer_model)):
        for n in names:
            for tag in ("origin", "axis", "limit"):
                if full[n].find(tag).attrib != other[n].find(tag).attrib:
                    raise ValueError(f"Split/full URDF mismatch: {n}/{tag}")
    steer_limits = np.array(
        [
            [float(full[n].find("limit").get(k)) for k in ("lower", "upper")]
            for n in STEERS
        ]
    )
    limit = np.deg2rad(post["steer_mechanical_limit_deg"])
    steer_limits[:, 0] = np.maximum(steer_limits[:, 0], -limit)
    steer_limits[:, 1] = np.minimum(steer_limits[:, 1], limit)
    for key, maximum in (
        ("torque_max_limit", [194, 194, 102, 102]),
        ("torque_rated_limit", [83, 83, 49, 49]),
    ):
        q = np.array(settings["waist"][key])
        if (
            q.shape != (4,)
            or not np.isfinite(q).all()
            or np.any(q <= 0)
            or np.any(q > maximum)
        ):
            raise ValueError("Waist torque configuration exceeds SDK bounds")
    bridge = sdk_root / "src/stark_sdk_py/control/dds_bridge/conf/busi.yaml"
    b = yaml.safe_load(bridge.read_text())["pc_bridge"]
    if not all(
        b[k]
        for k in (
            "enable_control_state_api",
            "hold_on_exit",
            "stop_on_parent_exit",
            "publish_only_after_first_state",
        )
    ):
        raise ValueError("SDK Hold/feedback/parent-exit gates must remain enabled")
    for name, index, start, dof in [("mobile_base", 0, 0, 8), ("waist", 1, 8, 4)]:
        slot = next(s for s in b["slots"] if s["name"] == name)
        if (slot["shm_slot_index"], slot["global_start_idx"], slot["dof"]) != (
            index,
            start,
            dof,
        ):
            raise ValueError("SDK motor mapping changed")
    for cfg in settings.values():
        for field in ("urdf_path", "package_dirs"):
            if cfg.get(field):
                cfg[field] = str((sdk_root / cfg[field]).resolve())
        cfg["dds_bridge_busi"] = str(output / "busi.yaml")
        cfg["network_interface"] = ""
    settings["waist"]["initial_positions"] = HOME.tolist()
    config["telemetry"] = {"enabled": False}
    (output / "source_robot_config.json").write_bytes(source.read_bytes())
    (output / "busi.yaml").write_bytes(bridge.read_bytes())
    (output / "robot_config.json").write_text(json.dumps(config, indent=2) + "\n")
    return settings, steer_limits


def require_validation(plan):
    evidence = json.loads((INPUT / "validation.json").read_text())
    if (
        not evidence["passed"]
        or not evidence["image_validation"]["all_images_detected"]
        or evidence["image_validation"]["images"] != 384
    ):
        raise ValueError("Run all 96 simulation stops and image validation first")
    if (
        evidence["urdf_sha256"] != digest(plan.urdf)
        or evidence["source"] != plan.source
    ):
        raise ValueError("Simulation validation is for a different model/plan")
    return evidence
