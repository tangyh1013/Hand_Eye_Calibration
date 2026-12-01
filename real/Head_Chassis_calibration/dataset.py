"""Measured waist FK and four native exposures for offline joint extrinsics."""

import json
from pathlib import Path

import numpy as np

from real.common.capture_feedback import RobotHistory
from real.common.motion import GripperKinematics, WAIST_NAMES, digest
from .cameras import CONFIG
from .plan import CAMERA_IDS, CAPTURE_TOLERANCE, FIXED_JOINT_TOLERANCE


def write_json(path, value):
    Path(path).write_text(
        json.dumps(value, indent=2, allow_nan=False) + "\n", encoding="utf-8"
    )


class CaptureSession:
    def __init__(self, output, plan, cameras):
        self.output, self.plan, self.cameras = Path(output), plan, cameras
        self.history = RobotHistory(plan.groups)
        self.kinematics = GripperKinematics(plan.urdf_path)
        self.count = 0
        self.manifest = {
            "format": "sw1_head_chassis_joint_extrinsic_capture_v1",
            "completed": False,
            "solve_during_capture": False,
            "reference_frame": "base_link",
            "camera_mount_frames": {
                n: "body_face" if n.startswith("head_") else "waist_link1"
                for n in CAMERA_IDS
            },
            "transform_convention": "T_parent_child maps child coordinates into parent; metres, radians",
            "joint_names": list(WAIST_NAMES),
            "waist_motor_data_recorded": True,
            "raw_whole_body_dds_recorded": False,
            "base_and_board_fixed_required": True,
            "base_monitor_limitation": "wheel/steering encoders monitored; cannot detect chassis sliding without encoder motion",
            "waist_joint1_hold_rad": plan.fixed_first_joint,
            "camera_config": CONFIG,
            "camera_startup": cameras.ready,
            "camera_intrinsics": None,
            "extrinsic_solution": None,
            "image_processing": "native ISP output to lossless RGB PNG; no application crop, resize or undistortion",
            "isp_rectification_status": "unknown; supply formal intrinsics for the saved output streams offline",
            "robot_feedback_timestamp_semantics": "SDK host publication MONOTONIC, not encoder acquisition",
            "hardware_camera_synchronization": "not established; four exposure timestamps saved independently",
            "capture_delay_after_stability_s": 1.0,
            "stable_dwell_s": 2.0,
            "selection": "earliest four-exposure cluster within stable start + [1.0,1.1] s, skew <=20 ms",
            "stable_window_timestamp_semantics": "host estimate from replay duration; not a shutter trigger",
            "board": {
                "model": "Q12-800-60",
                "outer_size_m": [0.8, 0.6],
                "inner_corners_xy": [11, 8],
                "square_size_m": 0.06,
                "object_points_m": [
                    [x * 0.06, y * 0.06, 0.0] for y in range(8) for x in range(11)
                ],
                "object_frame": "first inner corner; x along 11-corner row, y along 8-corner column",
                "T_base_board": None,
                "placement_hint_from_simulation": plan.board,
                "placement_is_measured": False,
                "corner_order_caution": "symmetric grid ordering must be reconciled offline; use the large floor board, not palm boards",
            },
            "source_fingerprints": plan.fingerprints,
        }
        model = self.output / "robot_model.urdf"
        model.write_bytes(plan.urdf_path.read_bytes())
        if digest(model) != plan.fingerprints["urdf"]:
            raise ValueError("URDF changed after trajectory validation")
        self.manifest["robot_model"] = {"path": model.name, "sha256": digest(model)}
        code = self.output / "capture_code"
        self.manifest["capture_code_sha256"] = {}
        for folder in (Path(__file__).parent, Path(__file__).parents[1] / "common"):
            for source in sorted(folder.glob("*.py")):
                if source.name.startswith("test_"):
                    continue
                relative = f"{folder.name}/{source.name}"
                target = code / relative
                target.parent.mkdir(parents=True, exist_ok=True)
                target.write_bytes(source.read_bytes())
                self.manifest["capture_code_sha256"][relative] = digest(source)
        self.finish(False)

    def observe(self, states):
        self.cameras.check_health()
        self.history.observe(states)

    def capture(self, event):
        start, end = event["stable_window_monotonic_ns_estimate"]
        if end - start < 1_999_000_000:
            raise ValueError("Capture requires a complete two-second stable dwell")
        target = start + 1_000_000_000
        capture_id = f"{event['id']}_{event['use']}"
        # Snapshot history before PNG compression; live history continues independently.
        history_window = self.history.window(start, end)
        paired_history = RobotHistory(self.plan.groups)
        paired_history.samples.extend(history_window)
        reply = self.cameras.capture(capture_id, target, end)
        if set(reply["images"]) != set(CAMERA_IDS):
            raise ValueError("A capture must contain all four cameras")
        observations = {}
        for camera in CAMERA_IDS:
            image = reply["images"][camera]
            exposure = image["exposure_monotonic_ns_estimate"]
            if not target <= exposure <= min(end, target + 100_000_000):
                raise RuntimeError(
                    "Camera exposure is outside the required stable interval"
                )
            feedback = paired_history.match(exposure)
            q = np.asarray(feedback["observed_q_rad"])
            error = float(np.max(np.abs(q - event["desired_waist_q_rad"])))
            if (
                error > CAPTURE_TOLERANCE
                or abs(q[0] - self.plan.fixed_first_joint) > FIXED_JOINT_TOLERANCE
            ):
                raise RuntimeError(
                    f"{camera}: exposure-paired waist feedback is outside tolerance"
                )
            positions = dict(zip(WAIST_NAMES, q, strict=True))
            observations[camera] = {
                **image,
                **feedback,
                "max_target_error_rad": error,
                **{
                    f"T_base_{frame}": self.kinematics.transform(
                        frame, positions
                    ).tolist()
                    for frame in ("body_face", "waist_link1")
                },
            }
        times = [v["exposure_monotonic_ns_estimate"] for v in observations.values()]
        if max(times) - min(times) > 20_000_000:
            raise RuntimeError("Four-camera exposure skew exceeds 20 ms")
        sample = {
            "id": event["id"],
            "use": event["use"],
            "reference_frame": "base_link",
            "desired_waist_q_rad": event["desired_waist_q_rad"],
            "stable_window_monotonic_ns_estimate": [start, end],
            "target_exposure_monotonic_ns_estimate": target,
            "four_camera_exposure_skew_ns": max(times) - min(times),
            "fixed_body_check_at_stop": event["fixed_body_check"],
            "cameras": observations,
            "camera_stats": reply["camera_stats"],
            "feedback_history": f"feedback/{capture_id}.json",
        }
        (self.output / "feedback").mkdir(exist_ok=True)
        (self.output / "points").mkdir(exist_ok=True)
        point = self.output / "points" / f"{capture_id}.json"
        if point.exists():
            raise FileExistsError(point)
        write_json(self.output / sample["feedback_history"], history_window)
        write_json(point, sample)
        with (self.output / "samples.jsonl").open("a", encoding="utf-8") as stream:
            stream.write(json.dumps(sample, allow_nan=False) + "\n")
        event["sample"] = point.relative_to(self.output).as_posix()
        self.count += 1
        print(
            f"[images] {capture_id}: four saved; skew={(max(times) - min(times)) / 1e6:.2f} ms",
            flush=True,
        )

    def finish(self, completed):
        expected = sum(s.capture is not None for s in self.plan.segments)
        self.manifest.update(
            completed=bool(completed and self.count == expected),
            expected_stops=expected,
            saved_stops=self.count,
            images_per_camera=self.count,
        )
        write_json(self.output / "dataset_manifest.json", self.manifest)
