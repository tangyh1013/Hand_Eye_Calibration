"""Convert the dedicated wrist capture plan with strict quality and site limits."""

from dataclasses import dataclass, fields
import json
from pathlib import Path

import numpy as np

from real.Wrist_calibration.sim_to_real_plan import Plan, prepare_plan
from real.common.motion import digest
from real.common.paths import WRIST_EXTRINSIC_PLAN as DEFAULT_TRAJECTORY
from sim.Wrist_calibration.camera_geometry import camera_assumptions
from sim.Wrist_calibration.wrist_extrinsic_motion import (
    ROOT, RULES, build_scene, WristExtrinsicChecks,
)


@dataclass(frozen=True)
class WristExtrinsicPlan(Plan):
    geometry_verification: dict
    calibration_task: str = "wrist_extrinsic_only"

    @property
    def capture_position_tolerance(self):
        return 0.03

    @property
    def capture_reference_frame(self):
        return "body_face"

    @property
    def record_raw_telemetry(self):
        return False

    def export(self):
        result = super().export()
        result.update(
            calibration_task=self.calibration_task,
            execution_revision="wrist_extrinsic_native_capture_v1",
            camera_assumptions=camera_assumptions(1632, 1264),
            capture_kind="one native active-wrist frame after 1 s stability; 2 s dwell",
            settled_position_tolerance_rad=self.capture_position_tolerance,
            capture_reference_frame=self.capture_reference_frame,
            raw_dds_recording_enabled=False,
            solve_during_capture=False,
            formal_intrinsics_required_for_capture=False,
            geometry_verification=self.geometry_verification,
            planning_lower_limits_rad=self.lower.tolist(),
            planning_upper_limits_rad=self.upper.tolist(),
        )
        return result


def prepare_extrinsic_plan(source_path=DEFAULT_TRAJECTORY, *, config_path, sdk_root, side="both", speed=0.5):
    from sim.Wrist_calibration.plan_wrist_extrinsic_motion import verify

    source_path = Path(source_path).resolve()
    source = json.loads(source_path.read_text())
    if source.get("calibration_task") != "wrist_extrinsic_only" or source["generation"]["planning_rules"] != RULES:
        raise ValueError("Expected the current wrist extrinsic-only plan and quality rules")
    if source["offline_calibration"].get("solve_during_capture") is not False:
        raise ValueError("Wrist calibration must be a separate offline step")
    required = {"wrist_extrinsic_motion.py", "plan_wrist_extrinsic_motion.py", "wrist_camera_preview.py", "camera_geometry.py"}
    if not required <= {Path(p).name for p in source["source_hashes"]}:
        raise ValueError("Missing wrist planning source provenance")
    for original, expected in source["source_hashes"].items():
        if "/sim/" not in original:
            raise ValueError(f"Unexpected planning source {original}")
        local = (ROOT.parent / original.split("/sim/", 1)[1]).resolve()
        local.relative_to(ROOT.parent)
        if digest(local) != expected:
            raise ValueError(f"Wrist planning source changed: {local}")
    if digest(source_path.parent / source["scene"]) != source["scene_sha256"]:
        raise ValueError("Wrist scene changed")
    base = prepare_plan(source_path, config_path, sdk_root, side=side, speed=speed, _extrinsic=True)
    _, model, data = build_scene(source["board"]["center_base_m"])
    checks = WristExtrinsicChecks(model, data)
    verification = verify(source, checks, images=False)
    values = {f.name: getattr(base, f.name) for f in fields(base)}
    values.update(lower=np.maximum(base.lower, checks.lo), upper=np.minimum(base.upper, checks.hi))
    return WristExtrinsicPlan(**values, geometry_verification=verification)
