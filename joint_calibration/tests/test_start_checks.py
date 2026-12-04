from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from eno_calibration.adapters.sdkpy.motion import MotionService
from eno_calibration.contracts import CaptureSpec
from eno_calibration.workflow import Session

ROOT = Path(__file__).resolve().parents[1]


@pytest.mark.parametrize('mode', ['isolated_noise', 'sustained_velocity', 'displacement', 'large_spike'])
def test_waist_position_confirms_isolated_velocity_noise(tmp_path, monkeypatch, mode):
    from eno_calibration.adapters.sdkpy import motion as module

    motion = MotionService(tmp_path, {}, [])
    now = 2_000_000_000
    monkeypatch.setattr(module, 'time', SimpleNamespace(monotonic_ns=lambda: now, monotonic=lambda: 2.))
    for i in range(101):
        motion.history.append(dict(host_ns=now-1_000_000_000+i*10_000_000,
            position=[0., 0., (i % 2)*.000006, 0.], velocity=[0.]*4, pose=[0.]*3, twist=[0.]*3))
    if mode == 'sustained_velocity':
        for row in list(motion.history)[-10:]:
            row['velocity'][2] = .0115
    elif mode == 'displacement':
        motion.history[-1]['position'][2] = .00051
    else:
        motion.history[-1]['velocity'][2] = .0115 if mode == 'isolated_noise' else .021
    assert (motion.stationary() is not None) == (mode == 'isolated_noise')


def test_start_requires_fresh_standstill_and_exposure_checks(tmp_path):
    now = 20.
    names = ('chassis_left', 'chassis_right', 'head_rear_left', 'head_rear_right')
    spec = CaptureSpec('rear', names, 96, False, True, requires_start_checks=True)
    session = Session(SimpleNamespace(spec=spec), None, dict(freshness_seconds=5),
                      root=tmp_path/'sessions', output=tmp_path/'out', clock=lambda: now)
    try:
        session.state = 'preview'
        session.preview_store.update('frame', dict(timestamp=now, placement_ready=True,
            alignment_check=dict(passed=True), cameras={n: dict(detected=True) for n in names}))
        assert not session.snapshot()['ready']
        checks = dict(standstill=dict(passed=False, reason='腰部位置变化超过 0.5 mrad'),
                      exposure=dict(passed=True, reason='已锁定'))
        session.preview_store.update('start_checks', dict(timestamp=now, checks=checks))
        assert not session.snapshot()['ready']
        with pytest.raises(ValueError, match='腰部位置变化'):
            session.request_start()
        checks['standstill'] = dict(passed=True, reason='停稳')
        session.preview_store.update('start_checks', dict(timestamp=now-2, checks=checks))
        assert not session.snapshot()['ready']
        now += 1.66
        session.preview_store.update('start_checks', dict(timestamp=now, checks=checks))
        assert session.snapshot()['ready']
        session.request_start()
        assert session.start_event.is_set()
    finally:
        session.close()


@pytest.mark.parametrize('failure', ['feedback', 'unlocked', None])
def test_preview_checks_only_feedback_and_manual_exposure_lock(tmp_path, failure):
    from eno_calibration.adapters.sdkpy import capture_worker as module

    capture = module.Capture(ROOT, 'rear', tmp_path/'preview', tmp_path/'dataset')
    capture.locked_after_ns = None if failure == 'unlocked' else 1_000_000_000
    window = None if failure == 'feedback' else (1_200_000_000, 2_200_000_000)
    feedback = SimpleNamespace(stationary_status=lambda: (window, '等待反馈' if window is None else '已停稳'))
    result = capture.start_checks(feedback)
    assert set(result) == {'standstill', 'exposure'}
    assert result['standstill']['passed'] == (failure != 'feedback')
    assert result['exposure']['passed'] == (failure != 'unlocked')


def test_frame_read_timing_excludes_detector_latency(tmp_path, monkeypatch):
    from eno_calibration.adapters.sdkpy import capture_worker as module

    capture = module.Capture(ROOT, 'rear', tmp_path/'preview', tmp_path/'dataset')
    capture.locked_after_ns = 1_000_000_000
    clock = [10_000_000_000]
    monkeypatch.setattr(module, 'time', SimpleNamespace(monotonic_ns=lambda: clock[0]))
    capture.bridge = SimpleNamespace(sample=lambda: None, convert=lambda stamp: stamp*1000)
    names = tuple(capture.config['camera_ids'])
    delays_ms = (30, 28, 25, 30)
    stamps = {name: clock[0]//1000-age*1000 for name, age in zip(names, delays_ms)}
    raw = np.zeros((24, 32, 3), dtype=np.uint8)
    maps = np.meshgrid(np.arange(32, dtype=np.float32), np.arange(24, dtype=np.float32))
    capture.rectify = {name: SimpleNamespace(size=(32, 24), maps=maps) for name in names}
    bundle = SimpleNamespace(images={name: raw for name in names}, metadata={'sensor_timestamp_us': stamps})

    def slow_detect(_):
        clock[0] += 415_000_000
        return None, {'reason': 'board_not_detected'}

    monkeypatch.setattr(module, 'detect', slow_detect)
    monkeypatch.setattr(capture.publisher, 'publish', lambda *_: None)
    record, _ = capture.read_images(SimpleNamespace(read_bundle=lambda: bundle))
    assert clock[0] == 11_660_000_000
    assert record['frame_read_timing'] == dict(exposure_to_read_ms=dict(zip(names, delays_ms)), exposure_span_ms=5.)
