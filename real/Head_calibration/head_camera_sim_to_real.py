"""Home both arms to pose2, then run right-arm head-camera calibration.

Default is offline. --execute uses the existing Stark aging-test lifecycle.
Capture events describe stable image-selection windows; camera recording is external.
"""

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


def main(argv=None):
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
    parser.add_argument("--plan", type=Path, default=SIM_PLAN)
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
    parser.add_argument("--output", type=Path, help="new run directory")
    args = parser.parse_args(argv)
    if args.execute and not args.network_interface:
        parser.error("--execute requires a DDS network_interface")
    plan = prepare_head_plan(
        args.plan, args.robot_config, args.sdk_root, speed=args.speed
    )
    mode_name = "real" if args.execute else "dry_run"
    output = (
        args.output
        or HERE
        / "artifacts"
        / (
            "head_right_"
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
    writer = CaptureWriter(output, plan, quiet=not args.execute)
    report = {
        "mode": mode_name,
        "hardware_commands_enabled": args.execute,
        "controlled_groups": list(plan.groups),
        "startup_homing_groups": list(plan.groups),
        "calibration_motion_groups": ["right_arm"],
        "calibration_hold_groups": list(plan.calibration_hold_groups),
        "capture_stable_dwell_s": CAPTURE_DWELL_S,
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
    try:
        report.update(
            execute(plan, args, output, writer, homing_preflight=preflight_head_homing)
            if args.execute
            else dry_run(plan, writer)
        )
    except BaseException as exc:
        report.update(completed=False, failure=repr(exc))
        raise
    finally:
        try:
            writer.close()
            if report["completed"] and writer.count != exported["capture_count"]:
                raise RuntimeError("Capture event count differs from the planned stops")
        except BaseException as exc:
            report.update(completed=False, logging_failure=repr(exc))
            raise
        finally:
            report["capture_events_written"] = writer.count
            (output / "run_report.json").write_text(json.dumps(report, indent=2) + "\n")
    print(f"[done] {writer.count} stable capture windows recorded")


if __name__ == "__main__":
    main()
