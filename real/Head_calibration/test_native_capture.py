from types import SimpleNamespace
import json
import time

import cv2
import numpy as np
import pytest

from real.Head_calibration.camera_capture import (
    CAMERA_IDS,
    WIDTH,
    HEIGHT,
    FrameBuffer,
    save_pair,
)
from real.Head_calibration.coverage_report import generate_coverage
from real.common.motion import digest


def fake_frame(camera=CAMERA_IDS[0], rgb=None, **kwargs):
    return SimpleNamespace(
        stream_id=camera,
        width=kwargs.get("width", WIDTH),
        height=HEIGHT,
        timestamp_us=kwargs.get("timestamp_us", time.time_ns() // 1000 - 10_000),
        to_rgb=lambda: SimpleNamespace(as_numpy=lambda: rgb),
    )


def test_frame_buffer_preserves_exposure_and_rejects_bad_mode_or_timestamp(monkeypatch):
    import real.Head_calibration.camera_capture as module

    monkeypatch.setattr(module.time, "monotonic_ns", lambda: 2_000_000_000)
    monkeypatch.setattr(module.time, "time_ns", lambda: 100_000_000_000)
    sink = FrameBuffer([0, 0])
    frame = fake_frame(timestamp_us=99_990_000)
    assert sink.put("unused", frame)
    selected = sink.snapshot()[CAMERA_IDS[0]][0]
    assert selected["exposure_monotonic_ns_estimate"] == 1_990_000_000
    assert selected["received_monotonic_ns"] == 2_000_000_000
    assert selected["exposure_timestamp_us"] == 99_990_000
    assert not sink.put("duplicate", frame)
    assert len(sink.snapshot()[CAMERA_IDS[0]]) == 1
    for bad in (
        fake_frame(width=640),
        fake_frame(timestamp_us=0),
        fake_frame(timestamp_us=99_000_000 - 1),
    ):
        rejected = FrameBuffer([0, 0])
        assert not rejected.put("bad", bad)
        with pytest.raises(RuntimeError, match="ingest"):
            rejected.snapshot()
    monkeypatch.setattr(module.time, "time_ns", lambda: 100_010_000_000)
    assert not sink.put("clock jump", frame)
    assert "clock offset jumped" in str(sink.error)


def test_png_pair_is_lossless_native_rgb_and_cannot_overwrite(tmp_path, monkeypatch):
    rgb = np.zeros((HEIGHT, WIDTH, 3), np.uint8)
    rgb[100:400, 100:400] = [250, 20, 5]
    pair = {
        c: {"frame": fake_frame(c, rgb), "exposure_monotonic_ns_estimate": 101}
        for c in CAMERA_IDS
    }
    result = save_pair(tmp_path, pair, "001_fit", 100)
    for camera in CAMERA_IDS:
        saved = cv2.cvtColor(
            cv2.imread(str(tmp_path / result[camera]["image"])), cv2.COLOR_BGR2RGB
        )
        np.testing.assert_array_equal(saved, rgb)
        assert result[camera]["selection_delay_ns"] == 1
    with pytest.raises(FileExistsError):
        save_pair(tmp_path, pair, "001_fit", 100)
    monkeypatch.setattr(cv2, "imencode", lambda *a: (False, None))
    with pytest.raises(RuntimeError, match="PNG encoding"):
        save_pair(tmp_path, pair, "002_fit", 100)


def test_real_image_coverage_detects_corners_and_excludes_validation(tmp_path):
    samples = []
    for sample_id, use, offset in (("001", "fit", 80), ("002", "validation", 900)):
        sample = {"id": sample_id, "use": use, "cameras": {}}
        for camera in CAMERA_IDS:
            image = np.full((HEIGHT, WIDTH, 3), 245, np.uint8)
            for y in range(9):
                for x in range(12):
                    if (x + y) % 2 == 0:
                        image[
                            220 + 30 * y : 220 + 30 * (y + 1),
                            offset + 30 * x : offset + 30 * (x + 1),
                        ] = 0
            path = tmp_path / f"{camera}_{sample_id}.png"
            assert cv2.imwrite(str(path), image)
            sample["cameras"][camera] = {"image": path.name, "sha256": digest(path)}
        samples.append(sample)
    (tmp_path / "samples.jsonl").write_text("\n".join(json.dumps(s) for s in samples))
    report = generate_coverage(tmp_path, workers=2)
    for camera in CAMERA_IDS:
        stats = report["cameras"][camera]
        assert stats["detected_fit_images"] == 1
        assert stats["detected_validation_images"] == 1
        counts = np.load(tmp_path / "coverage" / f"{camera}_counts.npy")
        assert counts[300, 200] == 1 and counts[300, 1000] == 0
        assert 2.9 < stats["corner_hull_coverage_percent"] < 3.2
    assert (tmp_path / "coverage" / "coverage_both.png").is_file()
