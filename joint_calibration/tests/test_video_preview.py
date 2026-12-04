"""Exercise the real video thread, native frame slot and preview transport offline."""
import json
from pathlib import Path
from queue import Empty, Queue
import threading
import time
from types import SimpleNamespace

import cv2
import numpy as np
import pytest

from eno_calibration.adapters.sdkpy.video_preview import VideoPreview
from eno_calibration.live_preview import LivePreview
from eno_calibration.preview import Publisher
from eno_sdkpy.cameras import FrameBundle, FrameSlot


NAMES = ('chassis_front_left', 'chassis_front_right', 'head_front_left', 'head_front_right')


class CameraSource:
    def __init__(self):
        self.slot = FrameSlot(name='video-test', provider='test')
        self.pending = Queue()
        self.readers = set()
        self.closed = False

    def read_bundle(self):
        self.readers.add(threading.get_ident())
        try:
            value = self.pending.get_nowait()
        except Empty:
            return None
        if isinstance(value, Exception):
            raise value
        self.slot.set(value)
        return self.slot.get()

    def close(self):
        self.closed = True
        self.slot.close()


def make_bundle(sequence, value):
    stamp = time.time_ns() // 1000
    return FrameBundle({name: np.full((24, 32, 3), value, np.uint8) for name in NAMES},
                       {'sequence': sequence, 'clock': 'sensor_realtime',
                        'sensor_timestamp_us': {name: stamp for name in NAMES}})


def rectifiers():
    maps = np.meshgrid(np.arange(32, dtype=np.float32), np.arange(24, dtype=np.float32))
    return {name: SimpleNamespace(output_size=(32, 24), maps=maps) for name in NAMES}


def test_video_preserves_capture_images_and_streams_without_detection(tmp_path):
    source = CameraSource()
    receiver = LivePreview(tmp_path, NAMES)
    receiver.start()
    first = make_bundle(1, 23)
    source.pending.put(first)
    try:
        with VideoPreview(source, rectifiers(), tmp_path, fps=100, width=16) as video:
            seen = receiver.wait_image(NAMES[0], None, 2)
            assert seen is not None
            stamp, jpeg = seen
            assert cv2.imdecode(np.frombuffer(jpeg, np.uint8), cv2.IMREAD_COLOR).shape == (12, 16, 3)
            raw = video.read_bundle()
            for name in NAMES:
                np.testing.assert_array_equal(raw.images[name], first.images[name])
            assert raw.metadata['sensor_timestamp_us'] == first.metadata['sensor_timestamp_us']

            # Detection publishes status only; it must not replace the video image.
            config = json.loads((Path(__file__).resolve().parents[1] / 'configs/web.json').read_text())
            config['separate_live_video'] = True
            Publisher(tmp_path, config, True).publish(
                {'id': 'live', 'cameras': {name: {'accepted': False} for name in NAMES}},
                first.images, 0, 96)
            assert receiver.frame()['preview']
            assert receiver.image(NAMES[0]) == seen

            source.pending.put(first)  # Re-reading an exposure must not re-publish it.
            second = make_bundle(2, 177)
            source.pending.put(second)
            assert receiver.wait_image(NAMES[0], stamp, 2) is not None
            assert receiver.metadata('video')['sequence'] == 2
            np.testing.assert_array_equal(video.read_bundle().images[NAMES[0]], second.images[NAMES[0]])
            assert source.readers == {video.thread.ident}
        assert not video.thread.is_alive()
        assert not source.closed  # The borrowed SDK device remains owned by its caller.
        assert source.slot.get() is not None
        assert not list(tmp_path.iterdir())
    finally:
        receiver.close()
        source.close()


def test_video_reader_failure_reaches_capture_and_thread_closes(tmp_path):
    source = CameraSource()
    try:
        with VideoPreview(source, rectifiers(), tmp_path, fps=100) as video:
            source.pending.put(RuntimeError('camera disconnected'))
            video.thread.join(2)
            assert not video.thread.is_alive()
            with pytest.raises(RuntimeError, match='camera disconnected'):
                video.read_bundle()
        assert not source.closed
    finally:
        source.close()


def test_video_tick_refreshes_prechecks_without_a_new_frame(tmp_path):
    source = CameraSource()
    ticks = Queue()
    try:
        with VideoPreview(source, rectifiers(), tmp_path, fps=100,
                          on_tick=lambda: ticks.put_nowait(threading.get_ident())) as video:
            assert ticks.get(timeout=1) == video.thread.ident
            assert ticks.get(timeout=1) == video.thread.ident
            assert source.slot.get() is None
    finally:
        source.close()
