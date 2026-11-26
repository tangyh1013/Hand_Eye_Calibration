"""Lossless PNG output at the actual camera resolution, with provenance."""

import re
import numpy as np
from real.common.motion import digest


def save_native_frames(output, pair, capture_id, target_ns, *, image_size=(1632, 1264), timestamp_key="exposure_monotonic_ns_estimate"):
    width, height = image_size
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
        if rgb.shape != (height, width, 3) or rgb.dtype != np.uint8:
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
            "selection_delay_ns": selected[timestamp_key]
            - target_ns,
        }
    return result

