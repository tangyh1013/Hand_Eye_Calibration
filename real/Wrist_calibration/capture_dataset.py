"""Eye-in-hand images and measured wrist poses; calibration is performed later."""

import json
from pathlib import Path

import numpy as np

from real.common.capture_feedback import RobotHistory, relative_gripper_transform
from real.common.motion import GripperKinematics, digest


def write_json(path, value):
    path.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n")


class WristCaptureSession:
    def __init__(self, output, plan, cameras):
        self.output, self.plan, self.cameras = output, plan, cameras
        self.history = RobotHistory()
        self.kinematics = GripperKinematics(plan.urdf_path)
        self.count = 0
        self.manifest = {
            "format": "sw1_wrist_eye_in_hand_capture_v1", "calibration_type": "eye_in_hand",
            "calibration_task": "wrist_extrinsic_only", "completed": False,
            "reference_frame": "body_face", "gripper_frames": {"wrist_left": "arm_link7_l", "wrist_right": "arm_link7_r"},
            "transform_convention": "T_parent_child maps child coordinates into parent; metres, radians",
            "camera_config": cameras.config, "camera_startup": cameras.ready,
            "image_processing": "native WebRTC decoded I420 converted to RGB PNG; no application resize/crop/undistortion; PNG does not undo transport compression",
            "camera_intrinsics": None, "extrinsic_solution": None, "solve_during_capture": False,
            "formal_intrinsics_required_for_capture": False,
            "waist_motor_data_recorded": False, "raw_whole_body_dds_recorded": False,
            "body_and_board_fixed_during_run_required": True,
            "capture_delay_after_stability_s": 1.0, "stable_dwell_s": 2.0,
            "selection": "one frame from active wrist after stable start + 1 s; see each image's timestamp basis",
            "clock_caution": "sender timestamp is retained unchanged; default selection and FK pairing use receiver arrival, NOT verified exposure. A full stable feedback window is retained for offline timing review.",
            "offline_equation": "T_body_face_gripper_i @ T_gripper_camera @ T_camera_board_i = T_body_face_board",
            "board": {
                "model": "Q12-800-60", "inner_corners_xy": [11, 8], "square_size_m": 0.06,
                "outer_size_m": [0.8, 0.6],
                "object_points_m": [[x * 0.06, y * 0.06, 0] for y in range(8) for x in range(11)],
                "object_frame": "first inner corner; x along 11-corner row, y along 8-corner column",
                "T_body_face_board": None,
                "corner_order_caution": "Resolve symmetric checkerboard orientation consistently before hand-eye solving",
            },
            "source_fingerprints": plan.fingerprints,
        }
        model = output / "robot_model.urdf"
        model.write_bytes(plan.urdf_path.read_bytes())
        if digest(model) != plan.fingerprints["urdf"]:
            raise ValueError("URDF changed after plan validation")
        self.manifest["robot_model"] = {"path": model.name, "sha256": digest(model)}
        code = output / "capture_code"
        code.mkdir()
        hashes = {}
        for directory, relative in ((Path(__file__).parent, Path("Wrist_calibration")), (Path(__file__).parents[1] / "common", Path("common"))):
            (code / relative).mkdir()
            for path in directory.glob("*.py"):
                if path.name.startswith("test_"):
                    continue
                target = relative / path.name
                (code / target).write_bytes(path.read_bytes())
                hashes[str(target)] = digest(path)
        self.manifest["capture_code_sha256"] = hashes
        self.finish(False)

    def observe(self, states):
        self.cameras.check_health()
        self.history.observe(states)

    def capture(self, event):
        start, end = event["stable_window_monotonic_ns_estimate"]
        if end - start < 1_999_000_000:
            raise ValueError("Wrist image requires a complete two-second stable window")
        gripper = event["gripper_frame"]
        camera = {"arm_link7_l": "wrist_left", "arm_link7_r": "wrist_right"}[gripper]
        capture_id = f"{event['id']}_{event['use']}"
        reply = self.cameras.capture(capture_id, start + 1_000_000_000, end, (camera,))
        if set(reply["images"]) != {camera}:
            raise ValueError("Saved wrist image does not match the active arm")
        image = reply["images"][camera]
        feedback = self.history.match(image["selection_monotonic_ns"])
        error = float(np.abs(np.asarray(feedback["observed_q_rad"]) - event["desired_arm_q_rad"]).max())
        if error > self.plan.capture_position_tolerance:
            raise RuntimeError("Image-paired measured arms are outside capture tolerance")
        observation = {**image, **feedback, "gripper_frame": gripper, "max_target_error_rad": error,
                       "T_body_face_gripper": relative_gripper_transform(self.kinematics, feedback["observed_q_rad"], gripper).tolist()}
        sample = {"id": event["id"], "use": event["use"], "reference_frame": "body_face", "gripper_frame": gripper,
                  "stable_window_monotonic_ns_estimate": [start, end], "cameras": {camera: observation},
                  "stable_feedback_window": self.history.window(start, end), "camera_stats": reply["camera_stats"]}
        path = self.output / "points" / f"{capture_id}.json"
        path.parent.mkdir(exist_ok=True)
        if path.exists():
            raise FileExistsError(path)
        write_json(path, sample)
        with (self.output / "samples.jsonl").open("a") as file:
            file.write(json.dumps(sample, allow_nan=False) + "\n")
        event.update(sample=path.relative_to(self.output).as_posix(), images={camera: image["image"]})
        self.count += 1
        print(f"[image] {capture_id}: {camera}; {image['pose_pairing_basis']}", flush=True)

    def finish(self, completed):
        expected = sum(s.capture is not None for s in self.plan.segments)
        self.manifest.update(completed=bool(completed and self.count == expected), expected_images=expected, saved_images=self.count)
        write_json(self.output / "dataset_manifest.json", self.manifest)
