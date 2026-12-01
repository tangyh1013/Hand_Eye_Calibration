#!/usr/bin/env python3
"""Front camera calibration: 12 stations / 96 poses; dry-run by default."""

import argparse
from contextlib import ExitStack
from datetime import datetime, timezone
import json
from pathlib import Path
import sys
from types import SimpleNamespace

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

import numpy as np
from real.common.motion import WAIST_NAMES
from real.common.paths import PROJECT_ROOT
from real.Head_Chassis_calibration.front_plan import (
    HOME,
    load_plan,
    require_front_channels,
)
from real.Head_Chassis_calibration.front_config import prepare, require_validation
from real.Head_Chassis_calibration.dataset import write_json
from real.Head_Chassis_calibration.plan import SDK_ROOT


def execute(plan, settings, steer_limits, output, interface, writer, observer, speed):
    import stark_telemetry as tlm
    from stark_sdk_py.robot import Robot
    from real.Head_Chassis_calibration.front_runtime import Driver

    robot = None
    tlm.configure(False)
    try:
        robot = Robot.load_from_config(
            file_path=str(output / "robot_config.json"),
            network_interface=interface,
            load_visualizers=False,
        )
        if set(robot.controllers) != {"mobile_base", "waist"}:
            raise RuntimeError("Unexpected SDK controller ownership")
        base = robot.get_base_controller("mobile_base")
        waist = robot.get_waist_controller("waist")
        if tuple(waist.joint_chain.names) != WAIST_NAMES:
            raise RuntimeError("Waist joint order changed")
        waist.reset_commanded_positions(from_robot=True)
        waist.set_base_acceleration(None)
        base.hard_stop()
        base.reset_post_process(from_robot=True)
        q = waist.get_state().position
        if np.max(np.abs(q - HOME)) > 0.03:
            raise RuntimeError(
                "Start in pose2; arbitrary initial-pose homing is not planned"
            )
        driver = Driver(plan, settings, steer_limits, writer, observer, speed)
        driver.q = np.array(q).copy()
        robot.add_control_loop(driver, base, waist)
        robot.run_control_loops()
        if not driver.done:
            raise RuntimeError("Motion stopped before all captures and waist return")
        return dict(
            completed=True,
            feedback_checks=driver.checks,
            sdk_runtime=robot.get_runtime_status(),
            final_wheel_odometry_estimate=driver.odom.pose.tolist(),
        )
    finally:
        try:
            if robot is not None:
                robot.close()
        finally:
            tlm.shutdown()


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("network_interface", nargs="?", default="eth0")
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--execute", action="store_true")
    mode.add_argument("--dry-run", action="store_true")
    parser.add_argument("--speed", type=float, default=0.5)
    parser.add_argument("--sdk-root", type=Path, default=SDK_ROOT)
    parser.add_argument(
        "--camera-config",
        type=Path,
        help="hardware.json with verified physical FRONT chassis channels",
    )
    parser.add_argument("--output", type=Path)
    args = parser.parse_args(argv)
    plan = load_plan(sdk_root=args.sdk_root)
    timeline = plan.timeline(args.speed)
    hardware = (
        json.loads(args.camera_config.read_text())
        if args.camera_config
        else json.loads(json.dumps(plan.hardware))
    )
    hardware["local_execution"] = {
        "station_motion": "SDK set_twist with measured-wheel relative odometry",
        "initial_alignment": "manual placement at reference station 0",
        "reference_navigation_initial_alignment_used": False,
        "base_speed_limits": [0.08 * args.speed, 0.08 * args.speed],
    }
    if (hardware["width"], hardware["height"], hardware["fps"]) != (1632, 1264, 30):
        parser.error("Reference collection uses native 1632x1264 at 30 Hz")
    if hardware["max_camera_skew_us"] != 10000:
        parser.error("Keep the 10 ms four-camera skew bound")
    # These checks precede ALL device constructors and SDK imports.
    if args.execute:
        require_front_channels(hardware)
        require_validation(plan)
        if hardware.get("front_channels_verified") is not True:
            parser.error(
                "Camera config must explicitly mark front_channels_verified=true after identifying the physical front pair"
            )
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S_%fZ")
    output = (
        args.output
        or PROJECT_ROOT
        / "output/real/Head_Chassis_calibration"
        / f"front_{'real' if args.execute else 'dry_run'}_{stamp}"
    ).resolve()
    if not output.is_relative_to((PROJECT_ROOT / "output").resolve()):
        parser.error("Use a new directory under project output/")
    output.mkdir(parents=True, exist_ok=False)
    report = dict(
        completed=False,
        hardware_opened=False,
        mode="real" if args.execute else "dry_run",
        output=str(output),
    )
    session = None
    print(f"[output] {output}", flush=True)
    print(
        "[plan] base + four waist axes; arms stay pose2; 12 stations / 96 stops; dwell >=2 s; images at stable +1 s",
        flush=True,
    )
    print(
        "[placement] Begin at reference station 0: board-normal distance 1.8 m, lateral -0.3 m, yaw -12 deg. Relative station positioning; no navigation runtime.",
        flush=True,
    )
    try:
        settings, limits = prepare(plan, args.sdk_root, output)
        write_json(output / "trajectory.json", timeline)
        write_json(output / "hardware.json", hardware)
        write_json(output / "nominal.json", plan.nominal)
        if not args.execute:
            for segment in timeline["segments"]:
                if segment["kind"] != "waist":
                    continue
                delta = np.abs(
                    np.array(segment["target_q_rad"]) - segment["start_q_rad"]
                )
                duration = segment["move_s"]
                if (
                    np.max(1.875 * delta / duration) > 0.15 + 1e-9
                    or np.max(5.774 * delta / duration**2) > 0.3 + 1e-9
                ):
                    raise RuntimeError("Dry plan exceeds limits")
            report.update(
                completed=True,
                captures=96,
                stations=12,
                camera_channels_bound=all(hardware["camera_ids"].values()),
                nominal_motion_and_dwell_s=timeline["duration_s"],
                extra_time="parking, steering, feedback settling, image saves",
            )
            print("[dry-run] passed; no DDS, cameras or motors opened", flush=True)
        else:
            from real.common.replay import CaptureWriter
            from real.Head_Chassis_calibration.cameras import CameraCapture
            from real.Head_Chassis_calibration.observer import FixedBodyObserver
            from real.Head_Chassis_calibration.front_base import ArmPose2Guard
            from real.Head_Chassis_calibration.front_dataset import Session

            with ExitStack() as stack:
                observer = FixedBodyObserver(
                    args.network_interface, guard=ArmPose2Guard()
                )
                stack.callback(observer.close)
                initial = observer.wait_ready()
                if (
                    np.max(np.abs(np.array(initial["waist_position_rad"]) - HOME))
                    > 0.03
                ):
                    raise RuntimeError("Set waist and arms to pose2 before starting")
                write_json(output / "startup_state.json", initial)
                cameras = CameraCapture(output, hardware)
                stack.callback(cameras.close)
                session = Session(output, plan, cameras)
                writer_plan = SimpleNamespace(
                    urdf_path=plan.urdf,
                    waist=HOME,
                    groups={"waist": WAIST_NAMES},
                    capture_reference_frame="chassis_base",
                )
                writer = CaptureWriter(
                    output,
                    writer_plan,
                    process_capture=session.capture,
                    observe_feedback=session.observe,
                )
                stack.callback(writer.close)
                report["hardware_opened"] = True
                report.update(
                    execute(
                        plan,
                        settings,
                        limits,
                        output,
                        args.network_interface,
                        writer,
                        observer,
                        args.speed,
                    )
                )
            if session.count != 96:
                raise RuntimeError("Incomplete 96-stop collection")
            session.finish(True)
            from Offline_calibration.head_chassis_extrinsics.report import coverage

            report["coverage"] = coverage(output)
            print(
                "[complete] 384 native images, measured joint data and coverage saved; extrinsics are solved offline",
                flush=True,
            )
    except BaseException as exc:
        report.update(completed=False, error=f"{type(exc).__name__}: {exc}")
        if session is not None and not session.manifest["complete"]:
            session.finish(False)
        raise
    finally:
        write_json(output / "run_report.json", report)


if __name__ == "__main__":
    main()
