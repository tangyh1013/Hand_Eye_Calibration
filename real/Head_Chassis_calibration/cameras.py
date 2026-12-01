"""Four native Argus streams, with exposure pairing in a separate process."""

from dataclasses import asdict
from pathlib import Path
import queue
import signal
import time
import traceback

from real.common.argus_frames import NativeFrameBuffer
from real.common.camera_process import CameraProcess
from real.common.native_images import save_native_frames
from .plan import CAMERA_IDS

WIDTH, HEIGHT, FPS = 1632, 1264, 60
CONFIG = {
    "cameras": [
        {"id": n, "width": WIDTH, "height": HEIGHT, "fps": FPS} for n in CAMERA_IDS
    ]
}


def select_frames(frames, target_ns, end_ns):
    """Earliest exposure cluster with <=20 ms skew, within +100 ms of target."""
    lists = {
        n: sorted(
            (
                f
                for f in frames[n]
                if target_ns
                <= f["exposure_monotonic_ns_estimate"]
                <= min(end_ns, target_ns + 100_000_000)
            ),
            key=lambda f: f["exposure_monotonic_ns_estimate"],
        )
        for n in CAMERA_IDS
    }
    if any(not values for values in lists.values()):
        raise RuntimeError("Missing native exposure in stable capture window")
    indices = {n: 0 for n in CAMERA_IDS}
    while True:
        selected = {n: lists[n][indices[n]] for n in CAMERA_IDS}
        times = {n: f["exposure_monotonic_ns_estimate"] for n, f in selected.items()}
        if max(times.values()) - min(times.values()) <= 20_000_000:
            return selected
        earliest = min(times, key=times.get)
        indices[earliest] += 1
        if indices[earliest] == len(lists[earliest]):
            raise RuntimeError("Four-camera exposure skew exceeds 20 ms")


def _worker(output, requests, replies, heartbeat):
    signal.signal(signal.SIGINT, signal.SIG_IGN)
    group = None
    try:
        import cv2
        from stark_sdk_py.media import CameraSet, ArgusCameraGroup

        cv2.setNumThreads(2)
        sink = NativeFrameBuffer(heartbeat, CAMERA_IDS, (WIDTH, HEIGHT))
        # SDK cameras.py binds the chassis devices only in the EnoS1 catalog.
        configs = CameraSet.from_dict(CONFIG, "EnoS1").argus_configs()
        if {c.stream_id for c in configs} != set(CAMERA_IDS):
            raise RuntimeError("All four named cameras are required")
        group = ArgusCameraGroup(configs, sink=sink)
        group.start()
        deadline = time.monotonic() + 20
        while True:
            stats = sink.stats()
            if all(s["buffered_frames"] >= 60 for s in stats.values()):
                break
            if time.monotonic() > deadline:
                raise TimeoutError(f"Four-camera warmup failed: {stats}")
            time.sleep(0.02)
        if any(s["observed_fps"] < 50 for s in stats.values()):
            raise RuntimeError(f"Native 60 Hz not sustained: {stats}")
        replies.put(
            {
                "kind": "ready",
                "config": CONFIG,
                "catalog": "EnoS1",
                "resolved_argus_configs": [asdict(c) for c in configs],
                "stats": stats,
            }
        )
        while True:
            if sink.error:
                raise RuntimeError("Camera ingest failed") from sink.error
            try:
                request = requests.get(timeout=0.1)
            except queue.Empty:
                continue
            if request is None:
                break
            selected = select_frames(
                sink.snapshot(), request["target_ns"], request["end_ns"]
            )
            images = save_native_frames(
                Path(output),
                selected,
                request["id"],
                request["target_ns"],
                image_size=(WIDTH, HEIGHT),
            )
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


class CameraCapture(CameraProcess):
    def __init__(self, output):
        super().__init__(output, _worker, CAMERA_IDS, name="head-chassis-cameras")
