#!/usr/bin/env python3
"""Launch joint calibration; retained helper functions support historical data."""

import argparse
from contextlib import ExitStack
from datetime import datetime, timezone
import json
from pathlib import Path
import sys

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

import numpy as np

from real.common.paths import PROJECT_ROOT
from real.common.replay import CaptureWriter
from real.common.runtime import SettledReplay
from real.Head_Chassis_calibration.dataset import CaptureSession, write_json
from real.Head_Chassis_calibration.plan import (
    DEFAULT_PLAN,
    SDK_ROOT,
    HOME,
    CAPTURE_TOLERANCE,
    prepare_plan,
)


def write_inputs(output, plan):
    (output / "source_trajectory.json").write_bytes(plan.source_path.read_bytes())
    (output / "source_sdk_config.json").write_bytes(plan.config_path.read_bytes())
    (output / "busi.yaml").write_bytes(plan.bridge_path.read_bytes())
    config = json.loads(json.dumps(plan.config))
    config["controllers"]["waist"]["dds_bridge_busi"] = str(output / "busi.yaml")
    config["controllers"]["waist"]["initial_positions"] = plan.segments[
        0
    ].origin.tolist()
    write_json(output / "robot_config.json", config)
    write_json(output / "replay_plan.json", plan.export())


def dry_run(plan):
    """200 Hz virtual clock, including continuous settling; no Robot/DDS/media IO."""
    replay = SettledReplay(plan.segments, position_tolerance=CAPTURE_TOLERANCE)
    q = plan.segments[0].origin.copy()
    events, tick = [], 0
    while not replay.done:
        tick += 1
        q, dq, ddq, event = replay.step(tick * 0.005, q, np.zeros(4))
        if q[0] != plan.fixed_first_joint or dq[0] != 0 or ddq[0] != 0:
            raise RuntimeError("Dry replay moved waist_joint1")
        if np.max(np.abs(dq)) > 0.15 + 1e-9 or np.max(np.abs(ddq)) > 0.30 + 1e-9:
            raise RuntimeError("Dry replay exceeded motion limits")
        if event is not None:
            events.append(
                {**event, "desired_waist_q_rad": q.tolist(), "synthetic_feedback": True}
            )
    expected = sum(s.capture is not None for s in plan.segments)
    if len(events) != expected or not np.allclose(
        q, [plan.fixed_first_joint, *HOME[1:]], atol=1e-12
    ):
        raise RuntimeError("Incomplete dry replay")
    return {
        "completed": True,
        "mode": "dry_run",
        "hardware_opened": False,
        "images_saved": 0,
        "virtual_duration_s": tick * 0.005,
        "feedback_checks": tick,
        "capture_count": len(events),
        "capture_events": events,
    }


def legacy_main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("network_interface", nargs="?", default="eth0")
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument(
        "--execute",
        action="store_true",
        help="open real waist hardware and four Argus cameras",
    )
    mode.add_argument(
        "--dry-run", action="store_true", help="default: validate offline, no devices"
    )
    parser.add_argument(
        "--speed",
        type=float,
        default=0.5,
        help="motion scaling in (0,1]; dwell remains 2 s",
    )
    parser.add_argument("--sdk-root", type=Path, default=SDK_ROOT)
    parser.add_argument("--plan", type=Path, default=DEFAULT_PLAN)
    parser.add_argument(
        "--output", type=Path, help="new directory beneath project output/"
    )
    parser.add_argument("--coverage-workers", type=int, default=4)
    args = parser.parse_args()
    if args.coverage_workers < 1:
        parser.error("--coverage-workers must be positive")
    plan = prepare_plan(args.plan, args.sdk_root, speed=args.speed)
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S_%fZ")
    mode_name = "real" if args.execute else "dry_run"
    output = (
        args.output
        or PROJECT_ROOT
        / "output/real/Head_Chassis_calibration"
        / f"head_chassis_{mode_name}_{stamp}"
    ).resolve()
    if not output.is_relative_to((PROJECT_ROOT / "output").resolve()):
        parser.error("--output must be below the project output/ directory")
    output.mkdir(parents=True, exist_ok=False)
    print(f"[output] {output}", flush=True)
    print(
        f"[motion] waist only; {plan.export()['capture_count']} stops; speed={args.speed}; dwell=2 s; capture at +1 s",
        flush=True,
    )
    report = {"completed": False, "mode": mode_name, "output": str(output)}
    session = None
    try:
        if not args.execute:
            write_inputs(output, plan)
            report.update(dry_run(plan))
            print(
                f"[dry-run] passed: {report['capture_count']} stops, {report['feedback_checks']} virtual cycles; no hardware opened",
                flush=True,
            )
        else:
            from real.Head_Chassis_calibration.cameras import CameraCapture
            from real.Head_Chassis_calibration.observer import FixedBodyObserver
            from real.Head_Chassis_calibration.runtime import execute

            # Cleanup always stops Robot first (inside execute), then writer, cameras, observer.
            with ExitStack() as stack:
                observer = FixedBodyObserver(args.network_interface)
                stack.callback(observer.close)
                initial = observer.wait_ready()
                plan = plan.from_observed_start(initial["waist_position_rad"])
                write_inputs(output, plan)
                write_json(output / "startup_read_only_state.json", initial)
                cameras = CameraCapture(output)
                stack.callback(cameras.close)
                session = CaptureSession(output, plan, cameras)
                writer = CaptureWriter(
                    output,
                    plan,
                    process_capture=session.capture,
                    observe_feedback=session.observe,
                )
                stack.callback(writer.close)
                report.update(
                    execute(plan, output, args.network_interface, writer, observer)
                )
            if session.count != plan.export()["capture_count"]:
                raise RuntimeError("Not all four-camera samples were saved")
            session.finish(True)
            report["saved_stops"] = session.count
            report["saved_images"] = session.count * 4
            # Detectors run only after waist/bridge and camera workers are closed.
            from real.Head_Chassis_calibration.coverage import generate_coverage

            report["coverage"] = generate_coverage(
                output, workers=args.coverage_workers
            )
            print(
                f"[complete] {session.count} stops / {session.count * 4} images and coverage saved",
                flush=True,
            )
    except BaseException as exc:
        report.update(completed=False, error=f"{type(exc).__name__}: {exc}")
        if session is not None:
            # Preserve a completed collection if only post-run coverage failed.
            if not session.manifest["completed"]:
                session.finish(False)
        raise
    finally:
        write_json(output / "run_report.json", report)


def main():
    # Keep recorded-dataset helpers importable; the entry now owns the complete
    # migrated reference workflow, whose Start action is in the calibration UI.
    import sys
    import subprocess
    launcher = Path(__file__).resolve().parents[2]/'joint_calibration/tools/launch.py'
    raise SystemExit(subprocess.call([sys.executable,str(launcher),'hardware',*sys.argv[1:]]))


if __name__ == "__main__":
    main()
