"""Native Argus timestamps and bounded frame storage for named cameras."""

from collections import deque
import threading
import time

import numpy as np


class NativeFrameBuffer:
    """Three seconds of immutable YUV frames, bounded independently for each eye."""

    def __init__(self, heartbeat, camera_ids, image_size, *, capacity=180):
        self.camera_ids = tuple(camera_ids)
        self.width, self.height = image_size
        self.frames = {camera: deque(maxlen=capacity) for camera in self.camera_ids}
        self.lock = threading.Lock()
        self.heartbeat = heartbeat
        self.error = None
        self.clock_offset_ns = None

    def put(self, key, frame):
        try:
            camera = frame.stream_id
            if camera not in self.frames or (frame.width, frame.height) != (
                self.width,
                self.height,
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
            self.heartbeat[self.camera_ids.index(camera)] = mono_after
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
