"""Native wrist WebRTC frames; retain the sender clock without inventing exposure time."""

from collections import deque
import json
from pathlib import Path
import queue
import signal
import threading
import time
import traceback

import numpy as np

from real.common.camera_process import CameraProcess
from real.common.native_images import save_native_frames

WIDTH, HEIGHT = 1632, 1264
CAMERA_IDS = ("wrist_left", "wrist_right")
FRAME_RETENTION_NS = 3_000_000_000


class WristFrameBuffer:
    def __init__(self, camera_ids, heartbeat, fps, *, source_clock="unknown", source_to_host_offset_ns=0):
        if not 2 <= fps <= 30 or source_clock not in ("unknown", "realtime"):
            raise ValueError("Wrist FPS must be 2..30; source clock is unknown or realtime")
        if source_clock == "unknown" and source_to_host_offset_ns:
            raise ValueError("A sender clock offset requires --source-clock realtime")
        self.camera_ids = tuple(camera_ids)
        # A media service may emit faster than requested. Keep a time window,
        # with a memory cap sufficient for three seconds even at 60 Hz.
        self.frames = {c: deque(maxlen=181) for c in camera_ids}
        self.heartbeat = heartbeat
        self.fps = fps
        self.source_clock = source_clock
        self.source_to_host_offset_ns = source_to_host_offset_ns
        self.clock_offset_ns = None
        self.lock = threading.Lock()
        self.error = None

    def put(self, camera, frame):
        try:
            if camera not in self.frames or (frame.width, frame.height) != (WIDTH, HEIGHT):
                raise ValueError(f"Unexpected wrist stream/resolution: {camera} {frame.width}x{frame.height}")
            if frame.timestamp_us <= 0:
                raise ValueError("Missing wrist sender timestamp")
            before = time.monotonic_ns()
            realtime = time.time_ns()
            now = time.monotonic_ns()
            offset = (before + now) // 2 - realtime
            if self.clock_offset_ns is not None and abs(offset - self.clock_offset_ns) > 5_000_000:
                raise RuntimeError("Host clock offset jumped by more than 5 ms")
            self.clock_offset_ns = offset
            source_mono = None
            if self.source_clock == "realtime":
                source_mono = int(frame.timestamp_us) * 1000 + self.source_to_host_offset_ns + offset
                if not -5_000_000 <= now - source_mono <= 1_000_000_000:
                    raise RuntimeError("Mapped wrist source timestamp is future/stale; check sender clock synchronization")
            reference = source_mono if source_mono is not None else now
            record = {
                "camera_id": camera, "sdk_source_timestamp_us": int(frame.timestamp_us),
                "stream_id": str(getattr(frame, "stream_id", "")),
                "webrtc_track_id": str(getattr(frame, "webrtc_track_id", "")),
                "peer_id": str(getattr(frame, "peer_id", "")),
                "source_clock": self.source_clock,
                "source_timestamp_semantics": "SDK forwarded sender timestamp; physical exposure semantics unverified",
                "received_monotonic_ns": now, "received_realtime_ns": realtime,
                "host_realtime_to_monotonic_offset_ns": offset,
                "source_to_host_realtime_offset_ns": self.source_to_host_offset_ns if source_mono is not None else None,
                "mapped_source_monotonic_ns": source_mono,
                "exposure_monotonic_ns_estimate": None,
                "selection_monotonic_ns": reference,
                "pose_pairing_basis": "mapped_sender_timestamp" if source_mono is not None else "receiver_arrival_proxy",
                "exposure_time_verified": False,
                "width": WIDTH, "height": HEIGHT, "frame": frame,
            }
            with self.lock:
                previous = self.frames[camera][-1] if self.frames[camera] else None
                if previous and record["sdk_source_timestamp_us"] < previous["sdk_source_timestamp_us"]:
                    raise RuntimeError("Wrist sender timestamp regressed")
                if previous and record["sdk_source_timestamp_us"] == previous["sdk_source_timestamp_us"]:
                    return False
                self.frames[camera].append(record)
                while self.frames[camera][0]["received_monotonic_ns"] < now - FRAME_RETENTION_NS:
                    self.frames[camera].popleft()
            self.heartbeat[self.camera_ids.index(camera)] = now
            return True
        except BaseException as exc:
            self.error = exc
            return False

    def snapshot(self):
        if self.error is not None:
            raise RuntimeError("Wrist frame ingest failed") from self.error
        with self.lock:
            return {k: list(v) for k, v in self.frames.items()}

    def stats(self):
        result = {}
        for c, frames in self.snapshot().items():
            times = np.array([f["received_monotonic_ns"] for f in frames], dtype=np.int64)
            intervals = np.diff(times) / 1e9
            result[c] = {"buffered_frames": len(frames), "observed_arrival_fps": float(1 / intervals.mean()) if len(intervals) else None}
        return result

    def select(self, camera_ids, target_ns, end_ns):
        if not camera_ids or not set(camera_ids) <= set(self.camera_ids):
            raise ValueError("Capture must name the active wrist camera")
        saved = self.snapshot()
        max_delay_ns = min(900_000_000, max(100_000_000, round(2.5e9 / self.fps)))
        selected = {}
        for c in camera_ids:
            candidates = [f for f in saved[c] if target_ns <= f["selection_monotonic_ns"] <= min(end_ns, target_ns + max_delay_ns)]
            if not candidates:
                raise RuntimeError(f"{c}: no fresh frame in stable window")
            selected[c] = min(candidates, key=lambda f: f["selection_monotonic_ns"])
        return selected


def _worker(output, requests, replies, heartbeat, config, options):
    signal.signal(signal.SIGINT, signal.SIG_IGN)
    session = unsubscribe = None
    ids = tuple(c["id"] for c in config["cameras"])
    try:
        import cv2
        from stark_sdk_py.media import CameraSet, MediaSessionParams, MediaSessionRunner, YuvFrame

        cv2.setNumThreads(2)
        fps = config["cameras"][0]["fps"]
        sink = WristFrameBuffer(ids, heartbeat, fps, source_clock=options["source_clock"], source_to_host_offset_ns=options["source_to_host_offset_ns"])
        cameras = CameraSet.from_dict(config, "EnoA1")
        params = MediaSessionParams.from_dict({
            "self_peer_id": "caller_wrist_calibration", "recv_audio": False,
            "recv_video_track_count": len(ids), "request_cameras": cameras.webrtc_requests(),
        })
        session = MediaSessionRunner(params)

        def failure(message):
            sink.error = RuntimeError(str(message))

        def frame_callback(frame):
            try:
                sink.put(cameras.resolve(frame), YuvFrame.from_remote_i420(frame))
            except BaseException as exc:
                sink.error = exc

        session.set_on_error(failure)
        unsubscribe = session.on_video(frame_callback, queued=False, latest_only=False)
        session.start()
        deadline = time.monotonic() + 30
        while True:
            stats = sink.stats()
            if all(s["buffered_frames"] >= fps for s in stats.values()):
                break
            if time.monotonic() > deadline:
                raise TimeoutError(f"Wrist cameras did not produce requested native frames: {stats}")
            time.sleep(0.02)
        if any(s["observed_arrival_fps"] < fps * 0.75 for s in stats.values()):
            raise RuntimeError(f"Requested wrist FPS unavailable; lower --camera-fps: {stats}")
        replies.put({"kind": "ready", "config": config, "webrtc_requests": cameras.webrtc_requests(),
                     "base_url": params.base_url, "remote_spec": params.remote_spec, "timestamp_options": options, "stats": stats})
        while True:
            if sink.error is not None:
                raise RuntimeError("Wrist acquisition failed") from sink.error
            try:
                request = requests.get(timeout=0.1)
            except queue.Empty:
                continue
            if request is None:
                break
            frames = sink.select(request["camera_ids"], request["target_ns"], request["end_ns"])
            images = save_native_frames(Path(output), frames, request["id"], request["target_ns"],
                                        image_size=(WIDTH, HEIGHT), timestamp_key="selection_monotonic_ns")
            replies.put({"kind": "capture", "id": request["id"], "images": images, "camera_stats": sink.stats()})
    except BaseException:
        replies.put({"kind": "error", "traceback": traceback.format_exc()})
    finally:
        try:
            if unsubscribe is not None:
                unsubscribe()
            if session is not None:
                session.stop()
        except BaseException:
            replies.put({"kind": "error", "traceback": traceback.format_exc()})
        finally:
            for i in range(len(ids)):
                heartbeat[i] = -1


class WristCameraCapture(CameraProcess):
    def __init__(self, output, *, arm="both", fps=10, source_clock="unknown", source_to_host_offset_ns=0):
        sides = ("left", "right") if arm == "both" else (arm,)
        if any(s not in ("left", "right") for s in sides):
            raise ValueError("Unknown arm")
        self.camera_ids = tuple(f"wrist_{s}" for s in sides)
        self.config = {"cameras": [{"id": c, "width": WIDTH, "height": HEIGHT, "fps": fps} for c in self.camera_ids]}
        options = {"source_clock": source_clock, "source_to_host_offset_ns": source_to_host_offset_ns}
        WristFrameBuffer(self.camera_ids, [0] * len(sides), fps, **options)
        super().__init__(output, _worker, self.camera_ids, worker_args=(self.config, options), name="wrist-cameras")


def main():
    import argparse
    from datetime import datetime, timezone
    parser = argparse.ArgumentParser(description="Read-only wrist camera probe; no robot control")
    parser.add_argument("--output", type=Path, help="default: output/real/Wrist_calibration/camera_probe_<UTC>")
    parser.add_argument("--camera-fps", type=int, default=10)
    args = parser.parse_args()
    args.output = (args.output or Path(__file__).resolve().parents[2]
                   / "output/real/Wrist_calibration"
                   / datetime.now(timezone.utc).strftime("camera_probe_%Y%m%dT%H%M%S_%fZ")).resolve()
    args.output.mkdir(parents=True, exist_ok=False)
    print(f"[output] {args.output}", flush=True)
    camera = WristCameraCapture(args.output, fps=args.camera_fps)
    try:
        target = time.monotonic_ns() + 200_000_000
        time.sleep(1)
        report = camera.capture("probe", target, time.monotonic_ns(), camera.camera_ids)
        report["startup"] = camera.ready
        (args.output / "camera_probe.json").write_text(json.dumps(report, indent=2) + "\n")
    finally:
        camera.close()


if __name__ == "__main__":
    main()
