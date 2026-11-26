"""Offline geometry preflight for the measured-pose return, before Hold release."""

import json
import xml.etree.ElementTree as ET
from pathlib import Path

import numpy as np
from real.common.motion import ARM_NAMES, digest
from real.Wrist_calibration.sim_to_real_plan import MAX_ACCELERATION, MAX_VELOCITY


def preflight_homing(plan, segment, output):
    # These dependencies are only needed when checking a real startup path.
    import mujoco
    import stark_calibration.preflight.arm as preflight_module
    from sim.Wrist_calibration.plan_calibration_motion import SceneChecks
    from stark_calibration.preflight.arm import ArmPreflightChecker
    from sim.Wrist_calibration.view_calibration_setup import URDF, build_scene

    if URDF.resolve() != plan.urdf_path or digest(URDF) != plan.fingerprints["urdf"]:
        raise ValueError("Homing preflight model differs from the validated plan")
    delta = np.abs(segment.target - segment.origin)
    peak_velocity = float(np.max(1.875 * delta / segment.move_s))
    peak_acceleration = float(np.max(10 / np.sqrt(3) * delta / segment.move_s**2))
    if (
        peak_velocity > MAX_VELOCITY * plan.speed + 1e-9
        or peak_acceleration > MAX_ACCELERATION * plan.speed**2 + 1e-9
    ):
        raise ValueError("Homing trajectory exceeds speed/acceleration limits")
    spec, _, _ = build_scene(
        movable_arms=True, board_center=np.asarray(plan.board["center_base_m"])
    )
    xml = ET.fromstring(spec.to_xml())
    actuators = ET.SubElement(xml, "actuator")
    for name in ARM_NAMES:
        ET.SubElement(actuators, "motor", name="preflight_" + name, joint=name)
    scene_path = output / "startup_homing_scene.xml"
    ET.ElementTree(xml).write(scene_path, encoding="utf-8", xml_declaration=True)
    model = mujoco.MjModel.from_xml_path(str(scene_path))
    data = mujoco.MjData(model)
    mujoco.mj_forward(model, data)
    addresses = np.array([int(model.joint(n).qposadr[0]) for n in ARM_NAMES])
    if getattr(plan, "calibration_task", None) == "wrist_extrinsic_only":
        if np.any(plan.lower < model.jnt_range[addresses, 0] - 1e-6) or np.any(plan.upper > model.jnt_range[addresses, 1] + 1e-6):
            raise ValueError("Extrinsic planning limits exceed the URDF")
    else:
        np.testing.assert_allclose(model.jnt_range[addresses, 0], plan.lower, atol=1e-6, rtol=0)
        np.testing.assert_allclose(model.jnt_range[addresses, 1], plan.upper, atol=1e-6, rtol=0)
    checks = SceneChecks(model, data)
    checker = ArmPreflightChecker(
        model, data, {"preflight": {}}, "left_arm", fixed_dual_arm=True
    )
    samples = max(2, int(np.ceil(float(np.max(delta)) / 0.01)) + 1)
    report = {
        "passed": False,
        "source_urdf_sha256": plan.fingerprints["urdf"],
        "source_plan_sha256": plan.fingerprints["source"],
        "stark_calibration_checker_sha256": digest(Path(preflight_module.__file__)),
        "scene_sha256": digest(scene_path),
        "joint_names": ARM_NAMES,
        "origin_rad": segment.origin.tolist(),
        "target_rad": segment.target.tolist(),
        "move_s": segment.move_s,
        "hold_s": segment.hold_s,
        "interpolation": "quintic_smoothstep",
        "peak_velocity_rad_s": peak_velocity,
        "peak_acceleration_rad_s2": peak_acceleration,
        "assumed_fixed_waist_pose2_rad": plan.waist.tolist(),
        "sampled_configurations": 0,
        "max_joint_sample_step_rad": float(np.max(delta)) / (samples - 1),
        "minimum_board_clearance_m": None,
        "baseline_overlap_increase_limit_m": 0.0005,
        "new_penetration_tolerance_m": 1e-5,
        "violations": [],
    }
    minimum_clearance = float("inf")
    # A quintic transition traverses this same joint-space line monotonically.
    for fraction in np.linspace(0.0, 1.0, samples):
        q = segment.origin + fraction * (segment.target - segment.origin)
        if np.any(q < plan.lower) or np.any(q > plan.upper):
            report["violations"].append({"check": "joint_limit", "fraction": float(fraction)})
            break
        checker.other_pose = q[7:]
        contacts = checker.pose_violations(q[:7])
        # Keep the calibration scene's existing per-geometry assembly tolerances.
        # Neither the starting pose nor its collisions become a new baseline.
        for contact in data.contact:
            pair = tuple(sorted(contact.geom))
            allowed = checks.baseline[pair] - 0.0005 if pair in checks.baseline else -1e-5
            if contact.dist < allowed:
                report["violations"].append({
                    "check": "collision", "fraction": float(fraction),
                    "geom_pair": [int(i) for i in pair],
                    "distance_m": float(contact.dist), "minimum_m": allowed,
                    "stark_calibration_contacts": contacts,
                })
                break
        clearance = checks.board_clearance()
        minimum_clearance = min(minimum_clearance, clearance)
        if clearance < 0.02 - 1e-10:
            report["violations"].append({
                "check": "board_clearance", "fraction": float(fraction),
                "clearance_m": clearance, "minimum_m": 0.02,
            })
        report["sampled_configurations"] += 1
        if report["violations"]:
            break
    if np.isfinite(minimum_clearance):
        report["minimum_board_clearance_m"] = minimum_clearance
    report["passed"] = not report["violations"]
    (output / "startup_homing.json").write_text(
        json.dumps(report, indent=2, allow_nan=False) + "\n"
    )
    if not report["passed"]:
        raise RuntimeError(
            "Startup return preflight failed; firmware Hold retained: "
            + str(report["violations"][0])
        )
    return report
