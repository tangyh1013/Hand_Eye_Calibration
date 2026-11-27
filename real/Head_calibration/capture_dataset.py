"""Exposure-paired eye-to-hand observations, with no waist motor measurements."""

import json
from pathlib import Path
import platform

import numpy as np

from real.Head_calibration.camera_capture import CAMERA_CONFIG, CAMERA_IDS
from real.Head_calibration.capture_data import (
    CAPTURE_DELAY_NS,
    RobotHistory,
    torso_wrist_transform,
)
from real.common.motion import GripperKinematics, digest


def write_json(path, data):
    path.write_text(
        json.dumps(data, indent=2, allow_nan=False) + "\n", encoding="utf-8"
    )


class HeadCaptureSession:
    def __init__(self, output, plan, cameras):
        self.output = output
        self.plan = plan
        self.cameras = cameras
        self.history = RobotHistory()
        self.kinematics = GripperKinematics(plan.urdf_path)
        self.count = 0
        self.manifest = {
            "format": "sw1_head_eye_to_hand_capture_v1",
            "completed": False,
            "calibration_type": "eye_to_hand",
            "calibration_task": getattr(plan, "calibration_task", "head_intrinsic_and_extrinsic"),
            "solve_during_capture": False,
            "extrinsic_solution": None,
            "formal_intrinsics_required_for_capture": False,
            "offline_workflow": "supply formal intrinsics for this saved stream, then estimate camera extrinsics and the fixed board mounting transform; validation samples stay held out",
            "reference_frame": "body_face",
            "gripper_frame": "r_wrist",
            "transform_convention": "T_parent_child maps child coordinates into parent; metres, radians",
            "waist_motor_data_recorded": False,
            "raw_whole_body_dds_recorded": False,
            "body_and_head_fixed_during_run_required": True,
            "robot_feedback_timestamp_semantics": "SDK host publication MONOTONIC, not encoder acquisition",
            "camera_config": CAMERA_CONFIG,
            "camera_startup": cameras.ready,
            "image_processing": "native ISP YUV converted to lossless RGB PNG; no application resize/crop/undistortion",
            "camera_intrinsics": None,
            "isp_rectification_status": "unknown; calibrate the saved output stream",
            "hardware_stereo_synchronization": "not established; both exposure times saved independently",
            "capture_delay_after_stability_s": 1.0,
            "stable_dwell_s": 2.0,
            "selection": "first available native exposure >= stable start + 1 s; delay <= 100 ms; pair skew <= 20 ms",
            "stable_window_timestamp_semantics": "host estimate from replay elapsed duration; not a shutter trigger",
            "board": {
                "model": "Q12-100-6",
                "inner_corners_xy": [11, 8],
                "square_size_m": 0.006,
                "object_points_m": [
                    [x * 0.006, y * 0.006, 0.0] for y in range(8) for x in range(11)
                ],
                "object_frame": "first inner corner; x along 11-corner row, y along 8-corner column",
                "attachment": "rigid on right wrist; mounting transform must be estimated, not assumed from simulation",
                "T_gripper_board": None,
                "corner_order_caution": "symmetric checkerboard can reverse corner order; resolve consistently for hand-eye fitting",
            },
            "source_fingerprints": plan.fingerprints,
            "python_version": platform.python_version(),
        }
        model = output / "robot_model.urdf"
        model.write_bytes(plan.urdf_path.read_bytes())
        if digest(model) != plan.fingerprints["urdf"]:
            raise ValueError("URDF changed after plan validation")
        self.manifest["robot_model"] = {
            "path": model.name,
            "sha256": digest(model),
            "scope": "static model provenance; geometry upstream of body_face cancels in captured FK",
        }
        code = output / "capture_code"
        code.mkdir()
        self.manifest["capture_code_sha256"] = {}
        for source in sorted(Path(__file__).parent.glob("*.py")):
            if source.name.startswith("test_"):
                continue
            (code / source.name).write_bytes(source.read_bytes())
            self.manifest["capture_code_sha256"][source.name] = digest(source)
        (code / "common").mkdir()
        for filename in (
            "paths.py",
            "replay.py",
            "runtime.py",
            "motion.py",
            "body_imu_observer.py",
            "capture_feedback.py",
            "camera_process.py",
            "native_images.py",
            "image_coverage.py",
        ):
            source = Path(__file__).parents[1] / "common" / filename
            relative = f"common/{filename}"
            (code / relative).write_bytes(source.read_bytes())
            self.manifest["capture_code_sha256"][relative] = digest(source)
        self.finish(completed=False)

    def observe(self, states):
        self.cameras.check_health()
        self.history.observe(states)

    def capture(self, event):
        start_ns, end_ns = event["stable_window_monotonic_ns_estimate"]
        if end_ns - start_ns < 1_999_000_000:
            raise ValueError("Capture requires the complete two-second stable window")
        target_ns = start_ns + CAPTURE_DELAY_NS
        capture_id = f"{event['id']}_{event['use']}"
        reply = self.cameras.capture(capture_id, target_ns, end_ns)
        observations = {}
        for camera in CAMERA_IDS:
            image = reply["images"][camera]
            exposure_ns = image["exposure_monotonic_ns_estimate"]
            feedback = self.history.match(exposure_ns)
            error = np.abs(
                np.asarray(feedback["observed_q_rad"]) - event["desired_arm_q_rad"]
            )
            if float(np.max(error)) > self.plan.capture_position_tolerance:
                raise RuntimeError(
                    f"{camera}: exposure-paired arm positions are outside capture tolerance"
                )
            observations[camera] = {
                **image,
                **feedback,
                "max_target_error_rad": float(np.max(error)),
                "T_body_face_r_wrist": torso_wrist_transform(
                    self.kinematics, feedback["observed_q_rad"]
                ).tolist(),
            }
        times = [o["exposure_monotonic_ns_estimate"] for o in observations.values()]
        sample = {
            "id": event["id"],
            "use": event["use"],
            "reference_frame": "body_face",
            "gripper_frame": "r_wrist",
            "desired_arm_q_rad": event["desired_arm_q_rad"],
            "stable_window_monotonic_ns_estimate": [start_ns, end_ns],
            "target_exposure_monotonic_ns_estimate": target_ns,
            "pair_exposure_skew_ns": max(times) - min(times),
            "cameras": observations,
            "camera_stats": reply["camera_stats"],
        }
        points = self.output / "points"
        points.mkdir(exist_ok=True)
        point_path = points / f"{capture_id}.json"
        if point_path.exists():
            raise FileExistsError(point_path)
        write_json(point_path, sample)
        with (self.output / "samples.jsonl").open("a", encoding="utf-8") as file:
            file.write(json.dumps(sample, allow_nan=False) + "\n")
        event["sample"] = point_path.relative_to(self.output).as_posix()
        event["images"] = {c: observations[c]["image"] for c in CAMERA_IDS}
        self.count += 1
        print(
            f"[images] {capture_id}: pair saved; skew={sample['pair_exposure_skew_ns'] / 1e6:.2f} ms",
            flush=True,
        )

    def finish(self, completed):
        expected = sum(s.capture is not None for s in self.plan.segments)
        self.manifest.update(
            completed=bool(completed and self.count == expected),
            expected_pairs=expected,
            saved_pairs=self.count,
            images_per_camera=self.count,
        )
        write_json(self.output / "dataset_manifest.json", self.manifest)
