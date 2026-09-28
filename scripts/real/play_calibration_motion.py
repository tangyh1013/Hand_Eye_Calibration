"""Single-arm SDK playback. Default: offline checks; hardware requires --execute.

Registers both arms, holds the inactive arm at its measured position, and
re-times the selected trajectory with settling checks. No waist or base commands.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import logging
import tempfile
import time
import xml.etree.ElementTree as ET
from pathlib import Path

import numpy as np
from hardware_session import BENCH_ROOT, load_hardware, open_session, stop_signals
from motion import FeedbackGuard, interpolate, positive, segment_duration, vector

LOGGER = logging.getLogger(__name__)
SDK_ROOT = Path(__file__).resolve().parents[3] / "Stark/stark_sdk_py"
NUMERIC_POLICY = (
    "max_velocity_rad_s",
    "max_acceleration_rad_s2",
    "minimum_segment_s",
    "command_period_s",
    "max_loop_delay_s",
    "state_timeout_s",
    "dds_timeout_s",
    "handoff_timeout_s",
    "drive_stable_s",
    "stale_s",
    "tracking_rad",
    "start_tolerance_rad",
    "settle_position_rad",
    "settle_velocity_rad_s",
    "settle_hold_s",
    "settle_timeout_s",
)


def prepare(plan: dict, config: dict, policy: dict, side: str) -> dict:
    """Validate both arms and isolate their controllers before any SDK import."""
    if plan.get("schema_version") != 1 or plan.get("units") != "rad":
        raise ValueError("Expected named-joint schema_version=1 and units=rad; not MuJoCo qpos")
    if side not in ("left", "right"):
        raise ValueError("Arm must be left or right")
    source = Path(plan["source_urdf"])
    if hashlib.sha256(source.read_bytes()).hexdigest() != plan["source_urdf_sha256"]:
        raise ValueError("Source URDF hash mismatch")
    for arm_side in ("left", "right"):
        arm = plan["arms"][arm_side]
        names = [f"arm_{arm_side}_link{i}_joint" for i in range(1, 8)]
        if arm["joint_names"] != names:
            raise ValueError("Joint order does not match the W1 SDK arm order")
        joints = {j.attrib["name"]: j for j in ET.parse(source).getroot().findall("joint")}
        lower = np.array([float(joints[n].find("limit").attrib["lower"]) for n in names])
        upper = np.array([float(joints[n].find("limit").attrib["upper"]) for n in names])
        if not np.array_equal(
            vector(arm["lower_rad"], "lower limits"), lower
        ) or not np.array_equal(vector(arm["upper_rad"], "upper limits"), upper):
            raise ValueError("Plan limits do not match source URDF")
        if not arm["poses"]:
            raise ValueError("No poses in plan")
        for value in [arm["start_rad"], *[pose["positions_rad"] for pose in arm["poses"]]]:
            q = vector(value, "target")
            if np.any(q < lower) or np.any(q > upper):
                raise ValueError("Target exceeds source joint limits")
    for name in NUMERIC_POLICY:
        positive(policy[name], name)
    if policy["settle_timeout_s"] <= policy["settle_hold_s"]:
        raise ValueError("Settling timeout must exceed continuous hold time")
    if policy["start_tolerance_rad"] > policy["tracking_rad"]:
        raise ValueError("Starting tolerance must not exceed tracking threshold")
    if policy["state_timeout_s"] <= policy["drive_stable_s"]:
        raise ValueError("State timeout must exceed drive stability time")
    effective_config = {"controllers": {}}
    model_hashes = {str(source.resolve()): plan["source_urdf_sha256"]}
    for arm_side in ("left", "right"):
        controller = dict(config["controllers"][f"{arm_side}_arm"])
        if (
            controller["type"] not in ("basic_arm", "advanced_arm")
            or controller.get("arm_dofs", 7) != 7
        ):
            raise ValueError("Only a seven-joint W1 arm controller is supported")
        for name in ("kp_default", "kd_default", "torque_max_limit", "torque_rated_limit"):
            if name not in controller:
                raise ValueError(f"{arm_side}_arm requires explicit {name} in the config")
            if np.any(vector(controller[name], name) <= 0):
                raise ValueError(f"{name} must be explicitly positive for each joint")
        if np.any(np.array(controller["torque_rated_limit"]) > controller["torque_max_limit"]):
            raise ValueError("Rated torque exceeds maximum torque")
        for name in ("urdf_path", "package_dirs", "dynamics_parameters"):
            if controller.get(name):
                controller[name] = str((SDK_ROOT / controller[name]).resolve(strict=True))
        effective_config["controllers"][f"{arm_side}_arm"] = controller
        if "urdf_path" in controller:
            model_hashes[controller["urdf_path"]] = hashlib.sha256(
                Path(controller["urdf_path"]).read_bytes()
            ).hexdigest()
    return {
        "plan": plan,
        "arm": side,
        "effective_config": effective_config,
        "policy": policy,
        "model_hashes": model_hashes,
    }


def replay(controller, arm: dict, policy: dict, torque_limits: list, log_path: Path) -> None:
    """Send one arm's trajectory; faults propagate immediately to SDK cleanup."""
    guard = FeedbackGuard(policy["stale_s"], policy["tracking_rad"], np.array(torque_limits))
    lower, upper = np.array(arm["lower_rad"]), np.array(arm["upper_rad"])
    period = policy["command_period_s"]
    desired = None

    def observe():
        state = controller.get_arm_state()
        q, dq = guard.check(state, time.monotonic(), desired)
        if np.any(q < lower) or np.any(q > upper):
            raise RuntimeError("Observed joint position exceeds source model limits")
        if np.max(np.abs(dq)) > policy["max_velocity_rad_s"]:
            raise RuntimeError("Observed joint velocity exceeds motion policy")
        return q, dq, state

    def send(q, dq):
        nonlocal desired
        q, dq = vector(q, "command positions"), vector(dq, "command velocities")
        if np.any(q < lower) or np.any(q > upper):
            raise RuntimeError("Command exceeds source joint limits")
        if np.max(np.abs(dq)) > policy["max_velocity_rad_s"] + 1e-10:
            raise RuntimeError("Command velocity exceeds policy")
        controller.set_arm_positions(q.tolist(), velocities=dq.tolist())
        desired = q.copy()

    deadline = time.monotonic() + policy["state_timeout_s"]
    initial_tick = None
    while True:
        if time.monotonic() > deadline:
            raise RuntimeError("Timed out waiting for fresh feedback; no trajectory sent")
        state = controller.get_arm_state()
        for name in ("positions", "velocities", "torques"):
            vector(state[name], name)
        if int(state["tick"]) > 0:
            q, dq = guard.check(state, time.monotonic(), None)
            if initial_tick is not None and guard.tick != initial_tick:
                break
            initial_tick = guard.tick
        time.sleep(period)
    q, dq, _ = observe()
    if np.max(np.abs(q - vector(arm["start_rad"], "start"))) > policy["start_tolerance_rad"]:
        raise RuntimeError("Not at the reviewed starting pose; refusing automatic approach motion")
    if np.max(np.abs(dq)) > policy["settle_velocity_rad_s"]:
        raise RuntimeError("Arm is not stationary at startup")
    send(q, np.zeros(7))
    log_path.parent.mkdir(parents=True, exist_ok=True)
    with log_path.open("x", encoding="utf-8") as log:
        for pose in arm["poses"]:
            target = vector(pose["positions_rad"], "target")
            start = desired.copy()
            duration = segment_duration(
                start,
                target,
                policy["max_velocity_rad_s"],
                policy["max_acceleration_rad_s2"],
                policy["minimum_segment_s"],
            )
            steps = int(np.ceil(duration / period))
            duration = steps * period
            LOGGER.info("Moving to %s over %.2f s", pose["name"], duration)
            deadline = time.monotonic()
            for step in range(steps + 1):
                time.sleep(max(0, deadline - time.monotonic()))
                if time.monotonic() - deadline > policy["max_loop_delay_s"]:
                    raise RuntimeError("Control loop missed its deadline")
                observe()
                send(*interpolate(start, target, step / steps, duration))
                deadline += period
            settled_since = None
            deadline = time.monotonic() + policy["settle_timeout_s"]
            while True:
                q, dq, state = observe()
                now = time.monotonic()
                if now > deadline:
                    raise RuntimeError(f"Failed to settle at {pose['name']}")
                if (
                    np.max(np.abs(q - target)) <= policy["settle_position_rad"]
                    and np.max(np.abs(dq)) <= policy["settle_velocity_rad_s"]
                ):
                    settled_since = now if settled_since is None else settled_since
                    if now - settled_since >= policy["settle_hold_s"]:
                        log.write(
                            json.dumps(
                                {
                                    "pose": pose["name"],
                                    "monotonic_s": now,
                                    "observed": state,
                                    "target_rad": target.tolist(),
                                }
                            )
                            + "\n"
                        )
                        log.flush()
                        LOGGER.info(
                            "Settled at %s (motion event only; no image captured)", pose["name"]
                        )
                        break
                else:
                    settled_since = None
                send(target, np.zeros(7))
                time.sleep(period)
        LOGGER.info("Sequence finished. Holding final pose; Ctrl+C closes SDK control.")
        while True:
            observe()
            send(desired, np.zeros(7))
            time.sleep(period)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--plan", type=Path, required=True)
    parser.add_argument(
        "--config", type=Path, required=True, help="Existing reviewed SDK controller config"
    )
    parser.add_argument("--policy", type=Path, required=True)
    parser.add_argument("--arm", choices=("left", "right"), required=True)
    parser.add_argument("--interface", help="Required only with --execute")
    parser.add_argument(
        "--execute",
        action="store_true",
        help="Connect hardware and run deployed startup gates before playback",
    )
    parser.add_argument("--bench-root", type=Path, default=BENCH_ROOT)
    parser.add_argument("--log", type=Path, default=Path("artifacts/real_motion/events.jsonl"))
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")
    plan, config, policy = [
        json.loads(path.read_text()) for path in (args.plan, args.config, args.policy)
    ]
    request = prepare(plan, config, policy, args.arm)
    arm = plan["arms"][args.arm]
    LOGGER.info(
        "Offline checks passed for %s: %d targets; this is NOT hardware preflight",
        args.arm,
        len(arm["poses"]),
    )
    if not args.execute:
        return
    if not args.interface:
        parser.error("--execute requires --interface")
    if args.log.exists():
        raise FileExistsError(f"Choose a new --log path: {args.log}")
    args.log.parent.mkdir(parents=True, exist_ok=True)
    for controller in request["effective_config"]["controllers"].values():
        controller["network_interface"] = args.interface
    with args.log.with_suffix(".run.json").open("x", encoding="utf-8") as manifest:
        json.dump(request, manifest, indent=2, allow_nan=False)
    try:
        with stop_signals(), tempfile.TemporaryDirectory(prefix="hand-eye-real-") as directory:
            hardware = load_hardware(args.bench_root)
            from stark_sdk_py.robot import Robot

            path = Path(directory) / "controller.json"
            path.write_text(json.dumps(request["effective_config"]))
            with open_session(
                request,
                path,
                args.interface,
                args.log.with_suffix(".bridge.log"),
                hardware,
                Robot.load_from_config,
            ) as controller:
                limits = request["effective_config"]["controllers"][f"{args.arm}_arm"][
                    "torque_max_limit"
                ]
                replay(controller, arm, policy, limits, args.log)
    except KeyboardInterrupt:
        LOGGER.info("Interrupted; SDK cleanup completed. No automatic return motion.")
    except Exception:
        LOGGER.exception("Hardware startup or playback failed; SDK cleanup attempted")
        raise


if __name__ == "__main__":
    main()
