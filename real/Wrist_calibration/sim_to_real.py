"""Wrist-camera calibration CLI. Default is offline; --execute selects hardware."""
import argparse
from datetime import datetime, timezone
import json
from pathlib import Path
import sys

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from real.common.replay import SDK_ROOT, ENO_ROOT, CaptureWriter, dry_run, execute, write_run_inputs
from real.Wrist_calibration.sim_to_real_plan import prepare_plan
from real.Wrist_calibration.startup_homing import preflight_homing

HERE = Path(__file__).resolve().parent
SIM_PLAN = HERE.parents[1] / "output/sim/Wrist_calibration/artifacts/calibration_motion/trajectory.json"

def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "network_interface",
        nargs="?",
        help="DDS interface, e.g. eth0; required with --execute",
    )
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--execute", action="store_true")
    mode.add_argument(
        "--dry-run",
        action="store_true",
        help="offline conversion and virtual feedback validation (default)",
    )
    parser.add_argument("--plan", type=Path, default=SIM_PLAN)
    parser.add_argument("--robot-config", type=Path, default=HERE / "robot_config.json")
    parser.add_argument("--sdk-root", type=Path, default=SDK_ROOT)
    parser.add_argument("--eno-root", type=Path, default=ENO_ROOT)
    parser.add_argument("--arm", choices=("left", "right", "both"), default="both")
    parser.add_argument(
        "--speed",
        type=float,
        default=0.5,
        help="movement time scale in (0,1]; dwell durations stay unchanged",
    )
    parser.add_argument(
        "--control-mode",
        choices=("direct",),
        default="direct",
        help="No automatic whole-body control handoff; PC mode must already be ready",
    )
    parser.add_argument(
        "--output",
        type=Path,
        help="new run directory (default: output/real/Wrist_calibration/<run>); never overwritten",
    )
    args = parser.parse_args(argv)
    if args.execute and not args.network_interface:
        parser.error("--execute requires a DDS network_interface")
    plan = prepare_plan(
        args.plan, args.robot_config, args.sdk_root, side=args.arm, speed=args.speed
    )
    label = "real" if args.execute else "dry_run"
    log_dir = args.output or HERE.parents[1] / "output/real/Wrist_calibration" / (
        label + "_" + datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S_%fZ")
    )
    log_dir = log_dir.resolve()
    log_dir.mkdir(parents=True, exist_ok=False)
    exported = plan.export()
    (log_dir / "trajectory.json").write_text(json.dumps(exported, indent=2) + "\n")
    write_run_inputs(plan, log_dir)
    writer = CaptureWriter(log_dir, plan, quiet=not args.execute)
    report = {
        "mode": label,
        "hardware_commands_enabled": args.execute,
        "completed": False,
    }
    print(
        f"[{label}] arm={args.arm}, captures={exported['capture_count']}, nominal={exported['nominal_duration_s']:.1f}s + startup/settling"
    )
    print(f"[output] {log_dir}")
    print(
        f"[board] required center in base_link, m: {exported['required_fixed_board']['center_base_m']}"
    )
    try:
        report.update(
            execute(plan, args, log_dir, writer, homing_preflight=preflight_homing)
            if args.execute
            else dry_run(plan, writer)
        )
    except BaseException as exc:
        report["completed"] = False
        report["failure"] = repr(exc)
        raise
    finally:
        try:
            writer.close()
            if report["completed"] and writer.count != exported["capture_count"]:
                raise RuntimeError("Capture event count differs from the selected plan")
        except BaseException as exc:
            report["completed"] = False
            report["logging_failure"] = repr(exc)
            raise
        finally:
            report["capture_events_written"] = writer.count
            (log_dir / "run_report.json").write_text(
                json.dumps(report, indent=2) + "\n"
            )
    print(
        f"[done] {writer.count} settled capture events recorded; camera images are not acquired by this script"
    )


if __name__ == "__main__":
    main()
