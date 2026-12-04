"""PhysicalCapture.images() reads the shared-memory frame on demand, not files; bounded image workers, no background reader."""
import json
import threading
from pathlib import Path
import cv2
import numpy as np
from eno_sdkpy.cameras import SharedFrameWriter, create_frame_segment, unlink_frame_segment
from eno_calibration.adapters.simulation.physics_worker import PhysicalCapture
from eno_calibration.checkerboard import detect
from eno_calibration.rectification import BoardPose

ROOT = Path(__file__).resolve().parents[1]


def capture(folder):
    c = PhysicalCapture.__new__(PhysicalCapture)
    c.folder = folder
    c.nominal = json.loads((ROOT/'configs/front/nominal.json').read_text())
    det = c.nominal['detector']
    c.camera_config = dict(cameras={n: {} for n in reversed(list(c.nominal['cameras']))}, width=det['width'], height=det['height'])
    c.image_pool = None
    rectifier = BoardPose(det)
    c.rectifiers = {name: rectifier for name in c.nominal['cameras']}
    c.last_sequence = -1; c.frames = None
    c.observations = dict(frames=[]); c.plan = [None]*3; c.published = []
    c.publisher = type('P', (), {'publish': lambda self, *a: c.published.append(a)})()
    return c


def test_images_reads_raw_frames_on_demand(tmp_path):
    c = capture(tmp_path); cfg = c.camera_config; names = list(cfg['cameras'])
    threads = threading.active_count()
    assert c.images() is None and not c.published  # segment not created yet
    create_frame_segment(tmp_path/'camera', names, cfg['width'], cfg['height'], preview_jpeg_quality=100)
    try:
        assert c.images() is None  # created, never written
        rng = np.random.default_rng(1)
        raw = {n: rng.integers(0, 256, (cfg['height'], cfg['width'], 3), dtype=np.uint8) for n in names}
        meta = dict(sequence=4, simulation_time_s=2., joint_exposure=dict(positions_rad={'a': .1}))
        writer = SharedFrameWriter(tmp_path/'camera', names, cfg['width'], cfg['height']); writer.write(raw, meta)
        record, images, got = c.images()
        assert got == meta and list(images) == list(c.nominal['cameras'])
        for name in c.nominal['cameras']:
            rect = cv2.remap(raw[name], *c.rectifiers[name].maps, cv2.INTER_LINEAR)
            np.testing.assert_array_equal(images[name], rect)
            points, details = detect(cv2.cvtColor(rect, cv2.COLOR_BGR2GRAY))
            assert record['cameras'][name]['accepted'] is (points is not None)
            assert record['cameras'][name]['reason'] == details['reason']
        assert len(c.published) == 1 and c.published[0][0] is record
        assert c.images() is None and len(c.published) == 1  # same sequence is not re-detected
        writer.write(raw, dict(meta, sequence=5))
        assert c.images()[2]['sequence'] == 5
        writer.close()
        # Owner re-creates the group: images() follows the new segment.
        create_frame_segment(tmp_path/'camera', names, cfg['width'], cfg['height'], preview_jpeg_quality=100)
        writer = SharedFrameWriter(tmp_path/'camera', names, cfg['width'], cfg['height']); writer.write(raw, dict(meta, sequence=1)); writer.close()
        assert c.images()[2]['sequence'] == 1
        assert threading.active_count() <= threads + 4  # bounded image workers; no reader thread
    finally:
        if c.image_pool is not None:c.image_pool.shutdown(wait=True,cancel_futures=True)
        c.close_frames(); unlink_frame_segment(tmp_path/'camera')

    assert threading.active_count() == threads
