"""Shared offline replay, 200 Hz hardware lifecycle and capture event logging."""

from builtins import BaseExceptionGroup
from importlib.util import find_spec
import json
from pathlib import Path
import queue
import signal
import sys
import threading
import time
from types import SimpleNamespace

import numpy as np
from .motion import (
    STARTUP_DRIVE_STABLE_S,
    WAIST_NAMES,
    GripperKinematics,
    digest,
    prepare_homing,
)
from .runtime import (
    SETTLE_TIMEOUT_S,
    FeedbackGuard,
    SettledReplay,
    arm_feedback,
    velocities,
)

SDK_ROOT = Path(find_spec("stark_sdk_py").origin).resolve().parents[2]
ENO_ROOT = SDK_ROOT.parent / "stark_eno_test"


def runtime_config(plan, log_dir):
    config = json.loads(plan.config_path.read_text())
    for controller in config["controllers"].values():
        controller["dds_bridge_busi"] = str((log_dir / plan.bridge_path.name).resolve())
    return config


def write_run_inputs(plan, log_dir):
    (log_dir / "source_robot_config.json").write_bytes(plan.config_path.read_bytes())
    (log_dir / plan.bridge_path.name).write_bytes(plan.bridge_path.read_bytes())
    (log_dir / "robot_config.json").write_text(
        json.dumps(runtime_config(plan, log_dir), indent=2) + "\n"
    )


def capture_record(event, states, desired, *, synthetic=False):
    now_ns = time.monotonic_ns() if not synthetic else None
    record = {
        **event,
        "synthetic_feedback": synthetic,
        "event_monotonic_ns": now_ns,
        "desired_arm_q_rad": desired.tolist(),
        "observed": {
            group: {
                **{
                    field: getattr(state, field).tolist()
                    for field in ("position", "velocity", "torque")
                },
                "tick": int(state.tick),
                "sample_tick": int(state.sample_tick),
                "published_monotonic_ns": int(state.published_monotonic_ns),
            }
            for group, state in states.items()
        },
    }
    if now_ns is not None and "stable_duration_s" in event:
        record["stable_window_monotonic_ns_estimate"] = [
            now_ns - round(event["stable_duration_s"] * 1e9),
            now_ns,
        ]
    return record


class CaptureWriter:
    """Keep JSON, FK and console IO out of the 200 Hz control worker."""

    def __init__(self, log_dir, plan, quiet=False, *, process_capture=None, observe_feedback=None):
        self.queue = queue.Queue(maxsize=128)
        self.error = None
        self.count = 0
        self.quiet = quiet
        self.log_dir = log_dir
        self.kinematics = GripperKinematics(plan.urdf_path)
        self.assumed_waist = plan.waist
        self.reference_frame = getattr(plan, "capture_reference_frame", "base_link")
        self.process_capture = process_capture
        self.observe_feedback = observe_feedback
        self.group_names = plan.groups
        self.file = (log_dir / "capture_events.jsonl").open("x", encoding="utf-8")
        self.thread = threading.Thread(
            target=self._run, name="calibration-capture-log", daemon=True
        )
        self.thread.start()

    def submit(self, record):
        if self.error is not None:
            raise RuntimeError("Capture logging failed") from self.error
        if record.get("synthetic_feedback") is True:
            # Virtual replay can produce an entire dataset in milliseconds.
            # Only the offline caller waits; hardware submission never blocks.
            self.queue.put(record, timeout=5)
        else:
            self.queue.put_nowait(record)

    def _run(self):
        try:
            while (record := self.queue.get()) is not None:
                if record.get("event") == "initial_position_ready":
                    with (self.log_dir / "initial_position_ready.json").open(
                        "x", encoding="utf-8"
                    ) as file:
                        file.write(json.dumps(record, indent=2, allow_nan=False) + "\n")
                    if not self.quiet:
                        print(
                            "[startup] initial arm position reached and settled; starting calibration",
                            flush=True,
                        )
                    continue
                positions = {
                    name: angle
                    for group, names in self.group_names.items()
                    for name, angle in zip(
                        names, record["observed"][group]["position"], strict=True
                    )
                }
                if self.reference_frame == "base_link":
                    positions.update(zip(WAIST_NAMES, self.assumed_waist, strict=True))
                    record["assumed_fixed_waist_pose2_rad"] = self.assumed_waist.tolist()
                    record["T_base_gripper_assuming_locked_waist"] = (
                        self.kinematics.transform(record["gripper_frame"], positions).tolist()
                    )
                else:
                    record["reference_frame"] = self.reference_frame
                    record["T_reference_gripper"] = np.linalg.solve(
                        self.kinematics.transform(self.reference_frame, positions),
                        self.kinematics.transform(record["gripper_frame"], positions),
                    ).tolist()
                if self.process_capture is not None and not record["synthetic_feedback"]:
                    self.process_capture(record)
                self.file.write(json.dumps(record, allow_nan=False) + "\n")
                self.file.flush()
                self.count += 1
                if not self.quiet:
                    print(
                        f"[capture-ready] {record['id']} {record['use']} t={record['elapsed_s']:.3f}s",
                        flush=True,
                    )
        except BaseException as exc:
            self.error = exc
        finally:
            self.file.close()

    def close(self):
        if self.thread.is_alive():
            # Called after control shutdown, outside the real-time worker.
            self.queue.put(None, timeout=5)
            self.thread.join(timeout=30 if self.process_capture is not None else 5)
        if self.thread.is_alive():
            raise TimeoutError("Capture writer did not finish")
        if self.error is not None:
            raise RuntimeError("Capture log is incomplete") from self.error


def dry_run(plan, writer):
    """Advance a virtual clock with ideal feedback; no SDK/DDS imports or sleeps."""
    groups = plan.groups
    hold_groups = getattr(plan, "calibration_hold_groups", ())
    runner = SettledReplay(
        (prepare_homing(plan, np.zeros(len(plan.joint_names))), *plan.segments),
        position_tolerance=plan.capture_position_tolerance,
    )
    guard = FeedbackGuard(plan)
    tick = 0
    for segment in runner.segments:
        started = runner.started
        for local in (
            0.0,
            segment.move_s * 0.5,
            segment.move_s * 0.999,
            segment.move_s + 1e-7,
            segment.move_s + segment.hold_s * 0.5 + 1e-7,
            segment.move_s + segment.hold_s + 2e-7,
        ):
            elapsed = started + local
            q, dq, _ = segment.sample(local)
            # Quantise both sides of the synthetic clock identically; otherwise
            # float/ns round trips can make a virtual publication look future-dated.
            now_ns = int((1000000.0 + elapsed) * 1e9)
            now = now_ns / 1e9
            tick += 1
            states = {}
            offset = 0
            for group, names in groups.items():
                selection = slice(offset, offset + len(names))
                offset += len(names)
                states[group] = SimpleNamespace(
                    position=q[selection],
                    velocity=dq[selection],
                    torque=np.zeros(len(names)),
                    temperature=np.full((len(names), 2), 25),
                    motor_status=np.full(len(names), 0x27, dtype=np.uint32),
                    tick=tick,
                    sample_tick=tick,
                    published_monotonic_ns=now_ns,
                )
            guard.check(
                states, now, q,
                fixed_groups=hold_groups if segment.side != "alignment" else (),
            )
            desired, _, _, event = runner.step(
                elapsed, arm_feedback(states, groups), velocities(states, groups)
            )
            if event:
                writer.submit(capture_record(event, states, desired, synthetic=True))
    if not runner.done:
        raise RuntimeError("Offline replay did not reach the final pose")
    return {
        "completed": True,
        "virtual_duration_s": runner.last_elapsed,
        "virtual_feedback_checks": tick,
    }


def execute(plan, args, log_dir, writer, *, homing_preflight):
    # These imports are deliberately unreachable from --dry-run.
    common = args.eno_root / "durability/common"
    sys.path.insert(0, str(common))
    import _hardware as hardware
    import _pose_replay as replay
    import _continuous_replay as continuous
    from _run_telemetry import start_telemetry, close_run
    import stark_telemetry as tlm
    from stark_sdk_py import STARK_SDK_PY_ROOT_DIR
    from stark_sdk_py.robot import Robot
    from real.common.body_imu_observer import BodyImuObserver

    groups = plan.groups
    hold_groups = getattr(plan, "calibration_hold_groups", ())
    right_only = tuple(groups) == ("right_arm",)
    observe_feedback = getattr(writer, "observe_feedback", None)
    selections = {}
    offset = 0
    for group, names in groups.items():
        selections[group] = slice(offset, offset + len(names))
        offset += len(names)

    if Path(STARK_SDK_PY_ROOT_DIR).resolve() != args.sdk_root.resolve():
        raise ValueError("The imported SDK does not match the validated --sdk-root")
    config_path = log_dir / "robot_config.json"
    if (
        digest(plan.config_path) != plan.fingerprints["config"]
        or json.loads(config_path.read_text()) != runtime_config(plan, log_dir)
        or digest(log_dir / plan.bridge_path.name) != plan.fingerprints["bridge"]
    ):
        raise ValueError("The runtime configuration changed after offline validation")

    robot = None
    imu_observer = None
    telemetry_started = False
    control_closed = False
    running = False
    stop_requested = threading.Event()
    gc_pause = continuous.MotionGcPause()
    old_handlers = {
        sig: signal.getsignal(sig) for sig in (signal.SIGINT, signal.SIGTERM)
    }

    def stop(signum, frame):
        stop_requested.set()
        if not running:
            raise KeyboardInterrupt

    for sig in old_handlers:
        signal.signal(sig, stop)
    failure = None
    try:
        gate = hardware.ArmDriveStartupGate(args.network_interface)
        try:
            gate.wait_until_ready(timeout_s=10)
            gate.wait_until_arms_ready(timeout_s=5)
        finally:
            gate.close()
        imu_observer = BodyImuObserver(
            args.network_interface,
            plan.urdf_path,
            **({"fixed_left_q": np.zeros(7)} if right_only else {}),
        )
        imu_observer.wait_ready(timeout_s=5)

        class ArmOnlyRobot(Robot):
            def start(self):
                if set(self.controllers) != set(groups):
                    raise RuntimeError(
                        "Controller registration differs from the planned arm scope"
                    )
                for controller in self.controllers.values():
                    controller.set_gravity_source(imu_observer.gravity)
                super().start()

        telemetry_started = True
        # Head datasets deliberately omit whole-body packets, including waist motors.
        # Explicit disable also prevents Robot from enabling its fallback recorder.
        start_telemetry(
            log_dir, enabled=getattr(plan, "record_raw_telemetry", True),
            topics=("rt/lowcmd", "rt/lowstate") if getattr(plan, "record_raw_telemetry", True) else (),
        )
        print(
            f"[control] {', '.join(groups)} only; no waist control/feedback; body IMU gravity; SDK global Hold retained"
        )
        robot = ArmOnlyRobot.load_from_config(
            file_path=str(config_path),
            network_interface=args.network_interface,
            load_visualizers=False,
        )
        if set(robot.controllers) != set(groups):
            raise RuntimeError("Unexpected registered controller set")
        replay.wait_for_fresh_state(
            robot, timeout_s=5, groups=tuple((g, len(n)) for g, n in groups.items())
        )
        robot.stop()
        controllers = {name: robot.controllers[name] for name in groups}
        states = {name: ctrl.get_state() for name, ctrl in controllers.items()}
        guard = FeedbackGuard(plan)
        entry_q = arm_feedback(states, groups)
        guard.check(states, time.monotonic(), entry_q)
        homing = prepare_homing(plan, entry_q)
        print(
            f"[startup] measured-to-zero return: max travel={np.max(np.abs(entry_q)):.6f} rad, "
            f"duration={homing.move_s:.2f}s; checking path while firmware Hold is active",
            flush=True,
        )
        homing_preflight(plan, homing, log_dir)
        print("[startup] return preflight passed", flush=True)
        runner = None
        startup_started = None
        replay_started = 0.0
        zero_velocity = np.zeros(len(plan.joint_names))

        def callback(loop, *owned):
            nonlocal runner, startup_started, replay_started
            if stop_requested.is_set():
                robot.stop_control_loops()
                return
            if writer.error is not None:
                raise RuntimeError("Capture writer failed") from writer.error
            states = {
                name: ctrl.get_state() for name, ctrl in zip(groups, owned, strict=True)
            }
            observed_left = imu_observer.fixed_left_positions() if right_only else None
            if runner is None:
                # Hard guards run every cycle while holding the measured entry.
                # Stationarity is a trajectory-entry condition, not a speed trip.
                guard.check(states, time.monotonic(), entry_q)
                if startup_started is None:
                    startup_started = loop.elapsed_s
                startup_elapsed = loop.elapsed_s - startup_started
                timeout_s = STARTUP_DRIVE_STABLE_S + SETTLE_TIMEOUT_S
                if startup_elapsed > timeout_s:
                    raise TimeoutError(
                        f"Startup hold did not settle within {timeout_s:.1f}s: "
                        f"max |dq|={np.max(np.abs(velocities(states, groups))):.6f} rad/s; "
                        "homing requires stationary feedback with |dq| <= 0.03 rad/s"
                    )
                if startup_elapsed >= STARTUP_DRIVE_STABLE_S and guard.start_ready(
                    states
                ):
                    runner = SettledReplay(
                        (homing, *plan.segments),
                        position_tolerance=plan.capture_position_tolerance,
                    )
                    replay_started = loop.elapsed_s
            if runner is None:
                desired, dq, ddq, event = entry_q, zero_velocity, zero_velocity, None
            else:
                desired, dq, ddq, event = runner.step(
                    loop.elapsed_s - replay_started,
                    arm_feedback(states, groups),
                    velocities(states, groups),
                )
            if runner is not None:
                guard.check(
                    states, time.monotonic(), desired,
                    fixed_groups=hold_groups if runner.index > 0 else (),
                )
            if observe_feedback is not None:
                observe_feedback(states)
            if runner is None or not runner.done:
                for name, controller in zip(groups, owned, strict=True):
                    selection = selections[name]
                    controller.set_positions(
                        desired[selection],
                        velocities=dq[selection],
                        accelerations=ddq[selection],
                    )
            if event:
                record = capture_record(event, states, desired)
                if observed_left is not None:
                    record["read_only_left_arm_q_rad"] = observed_left.tolist()
                writer.submit(record)
            if runner is not None and runner.done:
                robot.stop_control_loops()

        robot.add_control_loop(
            callback,
            *controllers.values(),
            on_late=continuous.timing_policy("wakeup", 0.05),
            on_overrun=continuous.timing_policy("callback", 0.05),
        )
        gc_pause.start()
        print(
            f"[drive] checking arm drives for {STARTUP_DRIVE_STABLE_S:.1f}s "
            "with continuous 200 Hz measured-position holds before alignment"
        )
        print(
            f"[startup] first move: {', '.join(groups)} to zero; calibration waits for measured settling"
        )
        robot.resume()
        running = True
        with tlm.defer_console():
            robot.run_control_loops()
        running = False
        robot.stop()
        if runner is None or not runner.done:
            raise InterruptedError(
                "Stopped before completing the calibration trajectory"
            )
        return {"completed": True, "elapsed_s": runner.last_elapsed}
    except BaseException as exc:
        failure = exc
        raise
    finally:
        running = False
        for sig in old_handlers:
            signal.signal(sig, signal.SIG_IGN)
        cleanup_errors = []
        if robot is not None:
            try:
                # SDK close faults producers and retains bridge Hold-on-exit;
                # stop() cannot submit Hold through an already-faulted channel.
                robot.close()
                control_closed = True
            except BaseException as exc:
                cleanup_errors.append(exc)
        else:
            control_closed = True
        if control_closed and gc_pause.active:
            try:
                gc_pause.restore(control_closed=True)
            except BaseException as exc:
                cleanup_errors.append(exc)
        if control_closed and imu_observer is not None:
            try:
                imu_observer.close()
            except BaseException as exc:
                cleanup_errors.append(exc)
        if control_closed and telemetry_started:
            try:
                close_run(None)
            except BaseException as exc:
                cleanup_errors.append(exc)
        for sig, handler in old_handlers.items():
            signal.signal(sig, handler)
        if cleanup_errors:
            raise BaseExceptionGroup(
                "Calibration cleanup failed",
                ([failure] if failure else []) + cleanup_errors,
            )
