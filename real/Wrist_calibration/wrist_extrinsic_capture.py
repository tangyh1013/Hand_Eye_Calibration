"""Collect native wrist images and arm feedback for later eye-in-hand calibration."""

from builtins import BaseExceptionGroup
from pathlib import Path
import sys

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

import argparse
from datetime import datetime, timezone
import json

from real.common.motion import digest
from real.common.replay import SDK_ROOT, ENO_ROOT, CaptureWriter, dry_run, execute, write_run_inputs
from real.Wrist_calibration.wrist_extrinsic_plan import prepare_extrinsic_plan
from real.Wrist_calibration.startup_homing import preflight_homing
from sim.Wrist_calibration.wrist_extrinsic_motion import DEFAULT_TRAJECTORY

HERE = Path(__file__).resolve().parent


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("network_interface", nargs="?", help="DDS interface, e.g. eth0")
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--execute", action="store_true")
    mode.add_argument("--dry-run", action="store_true", help="offline replay without cameras or control (default)")
    parser.add_argument("--plan", type=Path, default=DEFAULT_TRAJECTORY)
    parser.add_argument("--robot-config", type=Path, default=HERE / "robot_config.json")
    parser.add_argument("--sdk-root", type=Path, default=SDK_ROOT)
    parser.add_argument("--eno-root", type=Path, default=ENO_ROOT)
    parser.add_argument("--arm", choices=("both", "left", "right"), default="both")
    parser.add_argument("--speed", type=float, default=0.5, help="movement speed (0,1]; capture dwell remains 2 s")
    parser.add_argument("--camera-fps", type=int, choices=range(2, 31), default=10, metavar="2..30")
    parser.add_argument("--source-clock", choices=("unknown", "realtime"), default="unknown",
                        help="use realtime only when the sender clock mapping is independently known")
    parser.add_argument("--source-to-host-offset-ms", type=float, default=0,
                        help="host realtime minus sender timestamp; only with --source-clock realtime")
    parser.add_argument("--output", type=Path, help="new run directory (default: output/real/Wrist_calibration/<run>); never overwritten")
    args = parser.parse_args(argv)
    if args.execute and not args.network_interface:
        parser.error("--execute requires a DDS network_interface")
    if args.source_clock == "unknown" and args.source_to_host_offset_ms:
        parser.error("--source-to-host-offset-ms requires --source-clock realtime")
    # Validate the offset before starting a process or controller.
    offset_ns = round(args.source_to_host_offset_ms * 1e6)
    plan = prepare_extrinsic_plan(args.plan, config_path=args.robot_config, sdk_root=args.sdk_root,
                                  side=args.arm, speed=args.speed)
    label = "real" if args.execute else "dry_run"
    output = (args.output or HERE.parents[1] / "output/real/Wrist_calibration" / (
        f"wrist_extrinsic_{label}_" + datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S_%fZ")
    )).resolve()
    output.mkdir(parents=True, exist_ok=False)
    exported = plan.export()
    (output / "trajectory.json").write_text(json.dumps(exported, indent=2) + "\n")
    write_run_inputs(plan, output)
    if digest(plan.source_path) != plan.fingerprints["source"]:
        raise ValueError("Source trajectory changed during validation")
    (output / "source_simulation_trajectory.json").write_bytes(plan.source_path.read_bytes())
    report = {
        "mode": label, "calibration_task": plan.calibration_task, "completed": False,
        "hardware_commands_enabled": args.execute, "hardware_execution_entered": False,
        "controlled_groups": list(plan.groups), "startup_homing_groups": list(plan.groups),
        "selected_arm": args.arm, "capture_stable_dwell_s": 2.0, "capture_after_stable_s": 1.0,
        "requested_camera_fps": args.camera_fps, "image_size": [1632, 1264],
        "waist_motor_data_recorded": False, "raw_dds_recording_enabled": False,
        "extrinsic_calibration_executed": False,
    }
    print(f"[{label}] both arms home to pose2; arm={args.arm}; {exported['capture_count']} stops; no waist controller")
    print(f"[motion] speed={args.speed:g}; nominal={exported['nominal_duration_s']:.2f}s + startup/settling")
    print(f"[output] {output}")
    print("[capture] one native active-wrist image after 1 s stability; 2 s dwell; solve offline later")
    writer = cameras = session = None
    errors = []
    try:
        if args.execute:
            from real.Wrist_calibration.camera_capture import WristCameraCapture
            from real.Wrist_calibration.capture_dataset import WristCaptureSession

            print(f"[camera] checking native 1632x1264 @ {args.camera_fps} Hz before arm startup", flush=True)
            cameras = WristCameraCapture(output, arm=args.arm, fps=args.camera_fps,
                source_clock=args.source_clock, source_to_host_offset_ns=offset_ns)
            session = WristCaptureSession(output, plan, cameras)
        writer = CaptureWriter(output, plan, quiet=not args.execute,
                               process_capture=session.capture if session else None,
                               observe_feedback=session.observe if session else None)
        report["hardware_execution_entered"] = args.execute
        report.update(execute(plan, args, output, writer, homing_preflight=preflight_homing)
                      if args.execute else dry_run(plan, writer))
    except BaseException as exc:
        errors.append(exc)
        report.update(completed=False, failure=repr(exc))
    finally:
        # Motor control has already closed before draining image/feedback writes.
        for resource in (writer, cameras):
            if resource is not None:
                try:
                    resource.close()
                except BaseException as exc:
                    errors.append(exc)
        count = writer.count if writer else 0
        if report["completed"] and count != exported["capture_count"]:
            errors.append(RuntimeError("Capture event count differs from planned stops"))
        if session is not None and session.count != count:
            errors.append(RuntimeError("Saved image count differs from feedback event count"))
        report.update(completed=bool(report["completed"] and not errors), capture_events_written=count,
                      images_written=session.count if session else 0, errors=[repr(e) for e in errors])
        report["collection_completed"] = bool(session and report["completed"])
        if session is not None:
            session.finish(report["collection_completed"])
        (output / "run_report.json").write_text(json.dumps(report, indent=2) + "\n")
    if errors:
        if len(errors) == 1:
            raise errors[0]
        raise BaseExceptionGroup("Wrist collection failed", errors)
    if args.execute:
        from real.Wrist_calibration.coverage_report import generate_coverage

        try:
            report["coverage"] = generate_coverage(output)["cameras"]
            report["coverage_completed"] = True
        except BaseException as exc:
            report.update(completed=False, coverage_completed=False, coverage_failure=repr(exc))
            raise
        finally:
            (output / "run_report.json").write_text(json.dumps(report, indent=2) + "\n")
    print(f"[done] {count} stable stops; {report['images_written']} native images; {output}")


if __name__ == "__main__":
    main()
