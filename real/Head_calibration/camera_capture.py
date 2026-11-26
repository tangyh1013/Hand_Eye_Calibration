"""Native head-camera capture in a separate process; never drives robot motors."""

from collections import deque
from dataclasses import asdict
import json
import multiprocessing as mp
from pathlib import Path
import queue
import re
import signal
import threading
import time
import traceback

import numpy as np

from real.Head_calibration.capture_data import CAMERA_IDS, select_pair
from real.common.motion import digest

WIDTH, HEIGHT, FPS = 1632, 1264, 60
CAMERA_CONFIG = {
    "cameras": [
        {"id": camera, "width": WIDTH, "height": HEIGHT, "fps": FPS}
        for camera in CAMERA_IDS
    ]
}


class FrameBuffer:
    """Three seconds of immutable YUV frames, bounded independently for each eye."""

    def __init__(self, heartbeat):
        self.frames = {camera: deque(maxlen=180) for camera in CAMERA_IDS}
        self.lock = threading.Lock()
        self.heartbeat = heartbeat
        self.error = None
        self.clock_offset_ns = None

    def put(self, key, frame):
        try:
            camera = frame.stream_id
            if camera not in self.frames or (frame.width, frame.height) != (
                WIDTH,
                HEIGHT,
            ):
                raise ValueError(
                    f"Unexpected camera stream/mode: {camera} {frame.width}x{frame.height}"
                )
            mono_before = time.monotonic_ns()
            realtime = time.time_ns()
            mono_after = time.monotonic_ns()
            offset = (mono_before + mono_after) // 2 - realtime
            if (
                self.clock_offset_ns is not None
                and abs(offset - self.clock_offset_ns) > 5_000_000
            ):
                raise RuntimeError(
                    "Host REALTIME/MONOTONIC clock offset jumped by more than 5 ms"
                )
            self.clock_offset_ns = offset
            exposure = int(frame.timestamp_us) * 1000 + offset
            age = mono_after - exposure
            if frame.timestamp_us <= 0 or not -5_000_000 <= age <= 1_000_000_000:
                raise RuntimeError(
                    f"{camera}: invalid/stale exposure timestamp (age={age} ns)"
                )
            metadata = {
                "camera_id": camera,
                "exposure_timestamp_us": int(frame.timestamp_us),
                "exposure_clock": "CLOCK_REALTIME; SDK mid-exposure timestamp",
                "exposure_monotonic_ns_estimate": exposure,
                "received_monotonic_ns": mono_after,
                "realtime_to_monotonic_offset_ns": offset,
                "host_clock_mapping_half_interval_ns": (mono_after - mono_before + 1)
                // 2,
                "sdk_clock_mapping_uncertainty_ns": None,
                "width": frame.width,
                "height": frame.height,
                "frame": frame,
            }
            with self.lock:
                previous = self.frames[camera][-1] if self.frames[camera] else None
                if previous and frame.timestamp_us < previous["exposure_timestamp_us"]:
                    raise RuntimeError(f"{camera}: exposure timestamp regressed")
                if previous and frame.timestamp_us == previous["exposure_timestamp_us"]:
                    return False
                self.frames[camera].append(metadata)
            self.heartbeat[CAMERA_IDS.index(camera)] = mono_after
            return True
        except BaseException as exc:
            self.error = exc
            return False

    def snapshot(self):
        if self.error is not None:
            raise RuntimeError("Camera frame ingest failed") from self.error
        with self.lock:
            return {camera: list(frames) for camera, frames in self.frames.items()}

    def stats(self):
        result = {}
        for camera, frames in self.snapshot().items():
            timestamps = np.asarray(
                [f["exposure_timestamp_us"] for f in frames], dtype=np.int64
            )
            intervals = np.diff(timestamps) / 1e6
            result[camera] = {
                "buffered_frames": len(frames),
                "observed_fps": float(1 / np.mean(intervals))
                if len(intervals)
                else None,
                "maximum_frame_interval_ms": float(np.max(intervals) * 1000)
                if len(intervals)
                else None,
                "latest_exposure_timestamp_us": int(timestamps[-1])
                if len(timestamps)
                else None,
            }
        return result


def save_pair(output, pair, capture_id, target_ns):
    import cv2

    if not re.fullmatch(r"[A-Za-z0-9_-]+", capture_id):
        raise ValueError("Invalid capture filename")
    result = {}
    for camera, selected in pair.items():
        path = output / "images" / camera / f"{capture_id}.png"
        path.parent.mkdir(parents=True, exist_ok=True)
        if path.exists():
            raise FileExistsError(path)
        frame = selected["frame"]
        rgb = frame.to_rgb().as_numpy()
        if rgb.shape != (HEIGHT, WIDTH, 3) or rgb.dtype != np.uint8:
            raise ValueError(f"Unexpected RGB shape/dtype for {camera}")
        # Low PNG compression limits CPU time; every native pixel is retained.
        okay, encoded = cv2.imencode(
            ".png",
            cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR),
            [cv2.IMWRITE_PNG_COMPRESSION, 1],
        )
        if not okay:
            raise RuntimeError(f"PNG encoding failed for {camera}")
        with path.open("xb") as stream:
            stream.write(encoded.tobytes())
        result[camera] = {
            **{k: v for k, v in selected.items() if k != "frame"},
            "image": path.relative_to(output).as_posix(),
            "sha256": digest(path),
            "selection_delay_ns": selected["exposure_monotonic_ns_estimate"]
            - target_ns,
        }
    return result


def _camera_worker(output, requests, replies, heartbeat):
    # Parent owns Ctrl-C handling and closes cameras after the arm controllers.
    signal.signal(signal.SIGINT, signal.SIG_IGN)
    group = None
    try:
        import cv2
        from stark_sdk_py.media import CameraSet, ArgusCameraGroup

        cv2.setNumThreads(2)
        sink = FrameBuffer(heartbeat)
        cameras = CameraSet.from_dict(CAMERA_CONFIG, "EnoA1")
        configs = cameras.argus_configs()
        group = ArgusCameraGroup(configs, sink=sink)
        group.start()
        deadline = time.monotonic() + 20
        while True:
            stats = sink.stats()
            if all(s["buffered_frames"] >= 60 for s in stats.values()):
                break
            if time.monotonic() > deadline:
                raise TimeoutError(
                    f"Head cameras did not produce native frames: {stats}"
                )
            time.sleep(0.02)
        if any(s["observed_fps"] < 50 for s in stats.values()):
            raise RuntimeError(
                f"Head cameras cannot sustain the requested 60 Hz: {stats}"
            )
        replies.put(
            {
                "kind": "ready",
                "config": CAMERA_CONFIG,
                "resolved_argus_configs": [asdict(c) for c in configs],
                "stats": stats,
            }
        )
        while True:
            if sink.error is not None:
                raise RuntimeError("Camera acquisition failed") from sink.error
            try:
                request = requests.get(timeout=0.1)
            except queue.Empty:
                continue
            if request is None:
                break
            pair = select_pair(sink.snapshot(), request["target_ns"], request["end_ns"])
            images = save_pair(Path(output), pair, request["id"], request["target_ns"])
            replies.put(
                {
                    "kind": "capture",
                    "id": request["id"],
                    "images": images,
                    "camera_stats": sink.stats(),
                }
            )
    except BaseException:
        replies.put({"kind": "error", "traceback": traceback.format_exc()})
    finally:
        try:
            if group is not None:
                group.close()
        except BaseException:
            replies.put({"kind": "error", "traceback": traceback.format_exc()})
        finally:
            for i in range(len(CAMERA_IDS)):
                heartbeat[i] = -1


class CameraCapture:
    """Only metadata crosses the process boundary; native image buffers stay there."""

    def __init__(self, output):
        context = mp.get_context("spawn")
        self.requests = context.Queue(maxsize=2)
        self.replies = context.Queue(maxsize=4)
        self.heartbeat = context.Array("q", len(CAMERA_IDS), lock=False)
        self.process = context.Process(
            target=_camera_worker,
            args=(str(output), self.requests, self.replies, self.heartbeat),
            name="head-cameras",
        )
        self.process.start()
        try:
            self.ready = self._reply(timeout=60)
            if self.ready["kind"] != "ready":
                raise RuntimeError(f"Unexpected camera startup response: {self.ready}")
            self.check_health()
        except BaseException:
            self.close()
            raise

    def _reply(self, timeout):
        try:
            reply = self.replies.get(timeout=timeout)
        except queue.Empty as exc:
            raise TimeoutError("Camera process did not reply") from exc
        if reply["kind"] == "error":
            raise RuntimeError(reply["traceback"])
        return reply

    def check_health(self):
        now = time.monotonic_ns()
        # Shared integers avoid locks, IPC and image processing in the control loop.
        if any(t <= 0 or now - t > 1_000_000_000 for t in self.heartbeat):
            raise RuntimeError(
                "Head camera stream stopped or exceeded 1 s freshness limit"
            )

    def capture(self, capture_id, target_ns, end_ns):
        self.check_health()
        self.requests.put_nowait(
            {"id": capture_id, "target_ns": target_ns, "end_ns": end_ns}
        )
        result = self._reply(timeout=10)
        if result["kind"] != "capture" or result["id"] != capture_id:
            raise RuntimeError("Camera response does not match requested stop")
        return result

    def close(self):
        if self.process.is_alive():
            self.requests.put(None, timeout=2)
            self.process.join(timeout=15)
        if self.process.is_alive():
            self.process.terminate()
            self.process.join(timeout=5)
            raise TimeoutError("Camera process did not close cleanly")
        errors = []
        while True:
            try:
                result = self.replies.get_nowait()
            except queue.Empty:
                break
            if result["kind"] == "error":
                errors.append(result["traceback"])
        self.requests.close()
        self.replies.close()
        if errors or self.process.exitcode != 0:
            raise RuntimeError(
                f"Camera process failed (exit={self.process.exitcode}): {errors}"
            )


def main():
    """Read-only camera probe: native PNG pair and camera/timestamp diagnostics."""
    import argparse

    parser = argparse.ArgumentParser(description=main.__doc__)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=False)
    camera = CameraCapture(args.output)
    try:
        target = time.monotonic_ns() + 500_000_000
        time.sleep(1)
        report = camera.capture("probe", target, time.monotonic_ns())
        report["startup"] = camera.ready
        (args.output / "camera_probe.json").write_text(
            json.dumps(report, indent=2) + "\n"
        )
        print(json.dumps(report, indent=2), flush=True)
    finally:
        camera.close()


if __name__ == "__main__":
    main()
