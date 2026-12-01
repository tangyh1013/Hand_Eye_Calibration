"""Save four exposures, encoder brackets and station-local chessboard observations."""

import json
from pathlib import Path

import cv2
import numpy as np
from scipy.spatial.transform import Rotation

from real.common.capture_feedback import RobotHistory
from real.common.motion import WAIST_NAMES, digest
from Offline_calibration.head_chassis_extrinsics.images import Rectifier
from .front_plan import CAMERAS
from .dataset import write_json


class Session:
    def __init__(self, output, plan, cameras):
        self.output, self.plan, self.cameras = Path(output), plan, cameras
        self.history = RobotHistory({"waist": WAIST_NAMES})
        self.rectifier = Rectifier(plan.nominal)
        self.frames = []
        self.anchors = {}
        self.count = 0
        self.manifest = dict(
            complete=False,
            format="front_joint_extrinsics_v1",
            synthetic=False,
            camera_ids=list(CAMERAS),
            camera_startup=cameras.ready,
            joint_names=list(WAIST_NAMES),
            intrinsics_status=plan.nominal["intrinsics_status"],
            board_pose_scope="station_local_chassis_from_board",
            wheel_odometry="Relative estimate for station movement only; not calibration truth",
            clock_semantics="Exposure mapped REALTIME to MONOTONIC; encoder timestamps are SDK host publication, not encoder acquisition; stationary capture only",
            capture_delay_s=1.0,
            minimum_stable_dwell_s=2.0,
            max_camera_skew_us=10000,
            source=plan.source,
            urdf_sha256=digest(plan.urdf),
        )
        (self.output / "robot_model.urdf").write_bytes(plan.urdf.read_bytes())
        write_json(self.output / "nominal.json", plan.nominal)
        self.finish(False)

    def observe(self, states):
        self.cameras.check_health()
        self.history.observe(states)

    def capture(self, event):
        start, end = event["stable_window_monotonic_ns_estimate"]
        if end - start < 1_999_000_000:
            raise ValueError("Need two continuously stable seconds")
        history = RobotHistory({"waist": WAIST_NAMES})
        history.samples.extend(self.history.window(start, end))
        reply = self.cameras.capture(f"{self.count:03d}", start + 1_000_000_000, end)
        if set(reply["images"]) != set(CAMERAS):
            raise ValueError("Four native images required")
        times = [x["exposure_monotonic_ns_estimate"] for x in reply["images"].values()]
        if (
            max(times) - min(times) > 10_000_000
            or min(times) < start + 1_000_000_000
            or max(times) > min(end, start + 1_100_000_000)
        ):
            raise RuntimeError(
                "Exposure cluster outside stable +1 s / 10 ms skew limits"
            )
        frame = {k: event[k] for k in ("id", "station_id", "board_id", "split")}
        frame.update(cameras={}, use=event["use"])
        qs = []
        for name, meta in reply["images"].items():
            feedback = history.match(meta["exposure_monotonic_ns_estimate"])
            q = np.array(feedback["observed_q_rad"])
            qs.append(q)
            if np.max(np.abs(q - event["desired_waist_q_rad"])) > 0.01:
                raise RuntimeError("Exposure-paired waist position outside tolerance")
            evidence = feedback["feedback_pairing"]["waist"]
            if (
                np.max(
                    np.abs(
                        np.array(evidence["after"]["position"])
                        - evidence["before"]["position"]
                    )
                )
                > 0.0005
            ):
                raise RuntimeError("Waist was moving across the exposure bracket")
            record, _ = self.rectifier.detect(
                cv2.imread(str(self.output / meta["image"]))
            )
            if not record["accepted"]:
                raise RuntimeError(
                    f"{name}: large board not reliably detected; original image retained"
                )
            if name in CAMERAS[:2]:
                key = (event["station_id"], name)
                T = np.array(record["camera_from_board"])
                if key not in self.anchors:
                    self.anchors[key] = T
                anchor = self.anchors[key]
                translation = float(np.linalg.norm(T[:3, 3] - anchor[:3, 3]))
                rotation = float(
                    Rotation.from_matrix(T[:3, :3] @ anchor[:3, :3].T).magnitude()
                )
                record["station_drift"] = {
                    "translation_m": translation,
                    "rotation_rad": rotation,
                }
                if translation > 0.002 or rotation > 0.002:
                    raise RuntimeError(
                        "Image-measured board/base drift within station exceeds 2 mm / 0.002 rad"
                    )
            frame["cameras"][name] = {**meta, **feedback, **record}
        if np.max(np.ptp(np.array(qs), axis=0)) > 0.0005:
            raise RuntimeError("Four images do not share a stationary waist pose")
        frame["q_rad"] = np.mean(qs, axis=0).tolist()
        frame["wheel_odometry_xyyaw_estimate"] = event["wheel_odometry_xyyaw_estimate"]
        frame["base_motor_feedback"] = event["observed"]["base"]
        with (self.output / "feedback_windows.jsonl").open("a") as stream:
            stream.write(
                json.dumps({"id": event["id"], "samples": list(history.samples)}) + "\n"
            )
        with (self.output / "samples.jsonl").open("a") as stream:
            stream.write(json.dumps(frame) + "\n")
        self.frames.append(frame)
        self.count += 1
        self.finish(False)

    def finish(self, complete):
        self.manifest.update(
            complete=complete, captures=self.count, images=self.count * 4
        )
        write_json(self.output / "manifest.json", self.manifest)
        write_json(
            self.output / "observations.json",
            dict(complete=complete, synthetic=False, frames=self.frames),
        )
