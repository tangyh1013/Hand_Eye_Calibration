"""Camera process lifecycle shared by Argus head and WebRTC wrist collectors."""

import multiprocessing as mp
import queue
import time


class CameraProcess:
    """Only metadata crosses the process boundary; native image buffers stay there."""

    def __init__(self, output, worker, camera_ids, *, worker_args=(), name="calibration-cameras"):
        context = mp.get_context("spawn")
        self.requests = context.Queue(maxsize=2)
        self.replies = context.Queue(maxsize=4)
        self.heartbeat = context.Array("q", len(camera_ids), lock=False)
        self.process = context.Process(
            target=worker,
            args=(str(output), self.requests, self.replies, self.heartbeat, *worker_args),
            name=name,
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
                "Camera stream stopped or exceeded 1 s freshness limit"
            )

    def capture(self, capture_id, target_ns, end_ns, camera_ids=None):
        self.check_health()
        self.requests.put_nowait(
            {"id": capture_id, "target_ns": target_ns, "end_ns": end_ns, "camera_ids": camera_ids}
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

