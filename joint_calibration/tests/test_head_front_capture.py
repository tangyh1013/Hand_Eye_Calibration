from http.server import ThreadingHTTPServer
import json
from pathlib import Path
import threading
import time
from types import SimpleNamespace
from urllib.error import HTTPError
from urllib.request import Request, urlopen

import cv2
import numpy as np
import pytest

from eno_calibration.adapters.sdkpy.head_front_capture import CAMERAS, HeadFrontSession, MODE
from eno_calibration.adapters.web.server import handler
from eno_calibration.terminal import select_group

ROOT = Path(__file__).resolve().parents[1]


def _bundle():
    image = np.full((MODE['height'], MODE['width'], 3), 230, dtype=np.uint8)
    for row in range(9):
        for col in range(12):
            if (row + col) % 2 == 0:
                x, y = 520 + col * 48, 410 + row * 48
                image[y:y + 48, x:x + 48] = 20
    stamps = {CAMERAS[0]: 1_000_000, CAMERAS[1]: 1_008_000}
    return SimpleNamespace(images={name: image for name in CAMERAS}, metadata={'sensor_timestamp_us': stamps})


def test_hardware_menu_has_head_stereo_option():
    assert select_group(lambda _: '3', head_front=True) == 'head-front'
    assert select_group(lambda _: '2', head_front=True) == 'rear'


def test_head_front_web_saves_one_native_pair_and_rejects_duplicate(tmp_path):
    session = HeadFrontSession(ROOT, dict(zip(CAMERAS, (0, 1))), None, sessions=tmp_path)
    session._set('preview')
    bundle = _bundle()
    session._publish(bundle, time.monotonic_ns(), None)
    stop = threading.Event()
    with ThreadingHTTPServer(('127.0.0.1', 0), handler(session, 'fixture', stop)) as server:
        server.daemon_threads = True
        thread = threading.Thread(target=server.serve_forever, daemon=True)
        thread.start()
        url = f'http://127.0.0.1:{server.server_port}'
        try:
            with urlopen(url + '/', timeout=3) as page:
                assert '头部前双目采集' in page.read().decode()
            with urlopen(url + '/video.mjpg', timeout=3) as preview:
                assert preview.readline() == b'--frame\r\n'
            with pytest.raises(HTTPError) as outside:
                urlopen(url + '/video.mjpg?camera=chassis_left', timeout=3)
            assert outside.value.code == 404

            request = Request(url + '/api/start', method='POST', headers={'X-Calibration-Token': 'fixture'})
            with urlopen(request, timeout=3) as response:
                assert json.load(response)['captured'] == 1
            with pytest.raises(HTTPError) as duplicate:
                urlopen(request, timeout=3)
            assert duplicate.value.code == 409
        finally:
            stop.set()
            server.shutdown()
            thread.join(timeout=3)
            session.close()

    directory = session.output / 'samples/0001'
    sample = json.loads((directory / 'sample.json').read_text())
    assert sample['exposure_span_ms'] == 8.
    for name in CAMERAS:
        image = cv2.imread(str(directory / sample['cameras'][name]['image']))
        np.testing.assert_array_equal(image, bundle.images[name])
        assert len(sample['cameras'][name]['corner_pixels']) == 88
    assert sorted(path.name for path in session.samples.iterdir()) == ['0001']
