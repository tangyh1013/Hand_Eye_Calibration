import json
from pathlib import Path
import threading
import time
from types import SimpleNamespace

from eno_calibration.adapters.sdkpy.head_front_auto import AutoHeadFrontSession, frame_matches_pose
from eno_calibration.adapters.sdkpy import head_front_auto


def test_auto_capture_matches_both_exposures_to_settled_pose():
    pose = dict(event_monotonic_ns=1_000_000_000, desired_waist_q_rad=[.6, -.7, 0., 0.])
    frame = dict(
        exposures=(1_020_000_000, 1_025_000_000),
        stamps=(30, 31),
        feedback=dict(received_monotonic_ns=1_030_000_000, waist_rad=[.6, -.7, 0., 0.],
                      waist_rad_s=[0., 0., 0., 0.]),
        details={'left': {'detected': True}, 'right': {'detected': True}},
    )
    assert frame_matches_pose(frame, pose, (28, 29))
    assert not frame_matches_pose(frame, pose, (30, 31))
    assert not frame_matches_pose(dict(frame, exposures=(999_999_999, 1_025_000_000)), pose, (28, 29))
    assert not frame_matches_pose(dict(frame, feedback=dict(frame['feedback'], waist_rad=[.6, -.66, 0., 0.])),
                                  pose, (28, 29))


def test_web_start_queues_robot_initialization_for_main_thread(tmp_path, monkeypatch):
    root = Path(__file__).resolve().parents[1]
    plan = SimpleNamespace(export=lambda: {'capture_count': 48}, board={})
    session = AutoHeadFrontSession(root, {}, None, plan, sessions=tmp_path)
    session._set('preview')
    monkeypatch.setattr(session, '_can_save', lambda: True)
    invoked = []

    def replay():
        invoked.append(threading.current_thread())
        session._set('complete')

    monkeypatch.setattr(session, '_replay', replay)
    request = threading.Thread(target=session.request_start)
    request.start()
    request.join()
    assert session.state == 'capturing'
    assert not invoked

    session.run_pending()
    session.run_pending()
    assert invoked == [threading.main_thread()]

    session._set('error', 'control failed')
    session._camera_finished()
    assert session.state == 'error'


def test_automatic_capture_only_accepts_frames_after_verified_exposure_lock(tmp_path, monkeypatch):
    root = Path(__file__).resolve().parents[1]
    plan = SimpleNamespace(export=lambda: {'capture_count': 48}, board={})
    session = AutoHeadFrontSession(root, {}, None, plan, sessions=tmp_path)
    session.latest = {'details': {name: {'detected': True} for name in session.names}}
    session.exposure_warmup = time.monotonic() - 1.
    session.clock = SimpleNamespace(sample=lambda: None, convert=lambda stamp: stamp * 1000)
    calls = []

    def lock(group, ids, cancelled):
        calls.append((group, dict(ids)))
        assert not cancelled()
        return dict(mode='manual', verified_monotonic_ns=1_000_000)

    monkeypatch.setattr(head_front_auto, 'lock_exposure', lock)
    assert session._exposure_times((1001, 1002)) is None
    cameras = SimpleNamespace(group=object())
    session._after_preview_bundle(cameras)
    session._after_preview_bundle(cameras)
    assert calls == [(cameras.group, dict(zip(session.names, session.names)))]
    assert session._exposure_times((1000, 1002)) is None
    assert session._exposure_times((1001, 1002)) == (1_001_000, 1_002_000)
    assert json.loads((session.output / 'camera_exposure.json').read_text())['mode'] == 'manual'
