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


def select_frames(
    frames, target_ns, end_ns, camera_ids=CAMERA_IDS, max_skew_ns=20_000_000
):
    """Earliest cluster within the configured skew, within +100 ms of target."""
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
        for n in camera_ids
    }
    if any(not values for values in lists.values()):
        raise RuntimeError("Missing native exposure in stable capture window")
    indices = {n: 0 for n in camera_ids}
    while True:
        selected = {n: lists[n][indices[n]] for n in camera_ids}
        times = {n: f["exposure_monotonic_ns_estimate"] for n, f in selected.items()}
        if max(times.values()) - min(times.values()) <= max_skew_ns:
            return selected
        earliest = min(times, key=times.get)
        indices[earliest] += 1
        if indices[earliest] == len(lists[earliest]):
            raise RuntimeError(
                f"Four-camera exposure skew exceeds {max_skew_ns / 1e6:g} ms"
            )


def _worker(output, requests, replies, heartbeat, hardware=None):
    signal.signal(signal.SIGINT, signal.SIG_IGN)
    group = None
    try:
        import cv2
        from stark_sdk_py.media import CameraSet, ArgusCameraGroup

        cv2.setNumThreads(2)
        mapping = hardware["camera_ids"] if hardware else {n: n for n in CAMERA_IDS}
        ids = tuple(mapping.values())
        fps = hardware["fps"] if hardware else FPS
        config = {
            "cameras": [
                {"id": n, "width": WIDTH, "height": HEIGHT, "fps": fps} for n in ids
            ]
        }
        skew = hardware["max_camera_skew_us"] * 1000 if hardware else 20_000_000
        sink = NativeFrameBuffer(
            heartbeat, ids, (WIDTH, HEIGHT), capacity=int(fps * 4) if hardware else 180
        )
        # SDK cameras.py binds the chassis devices only in the EnoS1 catalog.
        configs = CameraSet.from_dict(config, "EnoS1").argus_configs()
        if {c.stream_id for c in configs} != set(ids):
            raise RuntimeError("All four named cameras are required")
        group = ArgusCameraGroup(configs, sink=sink)
        group.start()
        deadline = time.monotonic() + 20
        while True:
            stats = sink.stats()
            if all(s["buffered_frames"] >= fps for s in stats.values()):
                break
            if time.monotonic() > deadline:
                raise TimeoutError(f"Four-camera warmup failed: {stats}")
            time.sleep(0.02)
        if any(
            s["observed_fps"] < (fps * 0.8 if hardware else 50) for s in stats.values()
        ):
            raise RuntimeError(f"Native {fps} Hz not sustained: {stats}")
        replies.put(
            {
                "kind": "ready",
                "config": config,
                "logical_to_sdk": mapping,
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
                sink.snapshot(), request["target_ns"], request["end_ns"], ids, skew
            )
            images = save_native_frames(
                Path(output),
                {name: selected[physical] for name, physical in mapping.items()},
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
            for i in range(len(heartbeat)):
                heartbeat[i] = -1


class CameraCapture(CameraProcess):
    def __init__(self, output, hardware=None):
        ids = tuple(hardware["camera_ids"].values()) if hardware else CAMERA_IDS
        if len(ids) != 4 or len(set(ids)) != 4:
            raise ValueError("Four distinct physical camera streams required")
        super().__init__(
            output, _worker, ids, worker_args=(hardware,), name="head-chassis-cameras"
        )
