"""Home both arms to pose2, then run right-arm head-camera calibration.

Default is offline. --execute uses the existing Stark aging-test lifecycle.
--execute also saves one native head-camera pair per stop, then real-image coverage.
"""

from builtins import BaseExceptionGroup
from pathlib import Path
import sys

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

import argparse
from datetime import datetime, timezone
import json

from real.Head_calibration.head_camera_plan import (
    CAPTURE_DWELL_S,
    SIM_PLAN,
    prepare_head_plan,
    preflight_head_homing,
)
from real.common.replay import (
    SDK_ROOT,
    ENO_ROOT,
    CaptureWriter,
    dry_run,
    execute,
    write_run_inputs,
)
from real.common.motion import digest

HERE = Path(__file__).resolve().parent


def main(argv=None, *, default_plan=SIM_PLAN):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "network_interface", nargs="?", help="e.g. eth0; required for --execute"
    )
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--execute", action="store_true")
    mode.add_argument(
        "--dry-run",
        action="store_true",
        help="offline validation and virtual replay (default)",
    )
    parser.add_argument("--plan", type=Path, default=default_plan)
    parser.add_argument(
        "--robot-config", type=Path, default=HERE / "head_camera_robot_config.json"
    )
    parser.add_argument("--sdk-root", type=Path, default=SDK_ROOT)
    parser.add_argument("--eno-root", type=Path, default=ENO_ROOT)
    parser.add_argument(
        "--speed",
        type=float,
        default=0.5,
        help="movement speed in (0,1]; every capture dwell remains 2 s",
    )
    parser.add_argument("--output", type=Path, help="new run directory (default: output/real/Head_calibration/<run>)")
    args = parser.parse_args(argv)
    if args.execute and not args.network_interface:
        parser.error("--execute requires a DDS network_interface")
    plan = prepare_head_plan(
        args.plan, args.robot_config, args.sdk_root, speed=args.speed
    )
    mode_name = "real" if args.execute else "dry_run"
    output = (
        args.output
        or HERE.parents[1]
        / "output/real/Head_calibration"
        / (
            ("head_extrinsic_right_" if plan.calibration_task == "head_extrinsic_only" else "head_right_")
            + mode_name
            + "_"
            + datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S_%fZ")
        )
    ).resolve()
    output.mkdir(parents=True, exist_ok=False)
    exported = plan.export()
    (output / "trajectory.json").write_text(json.dumps(exported, indent=2) + "\n")
    write_run_inputs(plan, output)
    if digest(plan.source_path) != plan.fingerprints["source"]:
        raise ValueError("Source trajectory changed during validation")
    (output / "source_simulation_trajectory.json").write_bytes(
        plan.source_path.read_bytes()
    )
    writer = None
    cameras = None
    session = None
    report = {
        "mode": mode_name,
        "hardware_commands_enabled": args.execute,
        "controlled_groups": list(plan.groups),
        "startup_homing_groups": list(plan.groups),
        "calibration_motion_groups": ["right_arm"],
        "calibration_hold_groups": list(plan.calibration_hold_groups),
        "capture_stable_dwell_s": CAPTURE_DWELL_S,
        "capture_after_stable_s": 1.0,
        "waist_motor_data_recorded": False,
        "raw_dds_recording_enabled": False,
        "calibration_task": plan.calibration_task,
        "extrinsic_calibration_executed": False,
        "hardware_execution_entered": False,
        "completed": False,
    }
    print(
        f"[{mode_name}] both arms home to pose2; then right_arm calibration + left_arm zero hold; "
        f"{exported['capture_count']} stops; stable dwell 2.0 s each; no waist control"
    )
    print(
        f"[motion] speed={args.speed:g}, nominal={exported['nominal_duration_s']:.2f}s + startup/settling"
    )
    print(f"[output] {output}")
    print("[capture] save images and measured poses now; calibration is a separate offline step")
    errors = []
    try:
        if args.execute:
            from real.Head_calibration.camera_capture import CameraCapture
            from real.Head_calibration.capture_dataset import HeadCaptureSession

            print("[camera] checking both native 1632x1264 @ 60 Hz streams before arm startup", flush=True)
            cameras = CameraCapture(output)
            session = HeadCaptureSession(output, plan, cameras)
        writer = CaptureWriter(output, plan, quiet=not args.execute,
            process_capture=session.capture if session else None,
            observe_feedback=session.observe if session else None)
        report["hardware_execution_entered"] = args.execute
        report.update(
            execute(plan, args, output, writer, homing_preflight=preflight_head_homing)
            if args.execute
            else dry_run(plan, writer)
        )
    except BaseException as exc:
        errors.append(exc)
        report.update(completed=False, failure=repr(exc))
    finally:
        # execute closes motor controllers first; finish in-flight image writes
        # before stopping the camera process. Attempt both closes on failure.
        for resource in (writer, cameras):
            if resource is not None:
                try:
                    resource.close()
                except BaseException as exc:
                    errors.append(exc)
        count = writer.count if writer is not None else 0
        if report["completed"] and count != exported["capture_count"]:
            errors.append(RuntimeError("Capture event count differs from the planned stops"))
        if session is not None and session.count != count:
            errors.append(RuntimeError("Image pair count differs from feedback event count"))
        report["completed"] = bool(report["completed"] and not errors)
        report["capture_events_written"] = count
        report["image_pairs_written"] = session.count if session else 0
        report["collection_completed"] = bool(session and report["completed"])
        if session is not None:
            session.finish(completed=report["collection_completed"])
        report["errors"] = [repr(e) for e in errors]
        (output / "run_report.json").write_text(json.dumps(report, indent=2) + "\n")
    if errors:
        if len(errors) == 1:
            raise errors[0]
        raise BaseExceptionGroup("Head calibration failed", errors)
    if args.execute:
        from real.Head_calibration.coverage_report import generate_coverage

        try:
            coverage = generate_coverage(output)
            report["coverage_completed"] = True
            report["coverage"] = coverage["cameras"]
        except BaseException as exc:
            report.update(completed=False, coverage_completed=False, coverage_failure=repr(exc))
            raise
        finally:
            (output / "run_report.json").write_text(json.dumps(report, indent=2) + "\n")
    print(f"[done] {count} stable windows; {report['image_pairs_written']} native image pairs; {output}")


if __name__ == "__main__":
    main()
