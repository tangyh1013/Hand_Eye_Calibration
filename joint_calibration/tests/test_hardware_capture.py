"""Offline contract tests; these never open a camera, DDS bridge or robot."""
import json
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock
import time
import threading
from contextlib import nullcontext
import numpy as np
import pytest
from eno_calibration.adapters.sdkpy.motion import JointTrajectory,MotionService,station_targets,source_config,sdk_root
from eno_calibration.adapters.sdkpy.backend import HardwareBackend,HardwareJob
from eno_calibration.adapters.sdkpy.capture_worker import Capture
from eno_calibration.application import create_session
from eno_sdkpy.joints import JointCommandBridge
from eno_sdkpy.session import SdkSession

ROOT=Path(__file__).resolve().parents[1]


def test_reference_quintic_and_actual_model_limits():
    import importlib.util
    from stark_sdk_py.dynamics.waist_kinematics import WaistKinematics
    spec=importlib.util.spec_from_file_location('sdk_quintic_test_reference',sdk_root()/'example/real/sw1_replay_qpos_quintic_demo.py')
    reference=importlib.util.module_from_spec(spec);spec.loader.exec_module(reference)
    cfg=json.loads(source_config().read_text())['controllers']['waist']
    kin=WaistKinematics(str(sdk_root()/cfg['urdf_path']),str(sdk_root()/cfg['package_dirs']))
    lo,hi=kin.get_joint_limits();vel=kin.robot.model.velocityLimit
    assert list(kin.robot.model.names)[1:]==['waist_joint1','waist_joint2','waist_joint3','body_face_joint']
    for group in ['front','rear']:
        plan=json.loads((ROOT/'configs'/group/'plan.json').read_text());positions=np.array([r['q_rad'] for r in plan])
        assert np.all(positions>=lo) and np.all(positions<=hi)
        curve=JointTrajectory(positions[0],positions[-1],vel)
        current=dict(waist=positions[0].tolist(),left_arm=[0.]*7,right_arm=[0.]*7)
        target=dict(current,waist=positions[-1].tolist(),duration_s=curve.duration)
        expected=reference.build_interpolated_trajectory(current,[target],.01,curve.duration,curve.duration,'quintic')
        times=[row['time'] for row in expected]
        samples=np.array([curve.at(t)[0] for t in times])
        np.testing.assert_allclose(samples,[row['waist'] for row in expected],atol=1e-15)
        assert np.max(abs(np.array([curve.at(t)[1] for t in times])))<=.15+1e-9
        assert np.max(abs(np.array([curve.at(t)[2] for t in times])))<=.3+1e-9
        np.testing.assert_array_equal(curve.at(-1)[0],positions[0])
        np.testing.assert_allclose(curve.at(curve.duration+1)[0],positions[-1])
        np.testing.assert_array_equal(curve.at(curve.duration+1)[1],np.zeros(4))


def test_stations_are_relative_and_rear_frame_rotates():
    plan=json.loads((ROOT/'configs/front/plan.json').read_text());initial=np.array([5.,-2.,.4])
    front=station_targets(plan,initial,'front');rear=station_targets(plan,initial,'rear')
    assert len(front)==12
    np.testing.assert_allclose(front[0],initial)
    np.testing.assert_allclose(rear[0],initial)
    for key in front:
        np.testing.assert_allclose(front[key][:2]-initial[:2],-(rear[key][:2]-initial[:2]),atol=1e-14)
        assert front[key][2]==rear[key][2]


def test_hardware_construction_is_read_only_and_rejects_unbound_cameras(tmp_path,bound_group):
    import shutil

    session=create_session(ROOT,bound_group,mode='hardware',sessions=tmp_path/'sessions')
    assert not session.spec.simulation_only
    assert session.state=='starting' and session.process is None
    session.clock=lambda:100.
    assert session.snapshot()['placement_guide'] is None
    session._set('preview')
    session.preview_store.update('frame',dict(timestamp=100.,placement_ready=True,
        cameras={name:dict(detected=True,in_guide=False) for name in session.names}))
    status=session.snapshot()
    assert status['placement_guide']==dict(bounds=session.config['guide_bounds'],
                                          station=session.backend.plan[0]['station'])
    assert not status['ready']
    assert set(status['start_checks']) == {'standstill', 'exposure'}
    session._set('capturing')
    assert session.snapshot()['placement_guide'] is None
    session.close()
    unbound_root=tmp_path/'unbound'
    shutil.copytree(ROOT/'configs',unbound_root/'configs')
    path=unbound_root/'configs'/bound_group/'hardware.json'
    config=json.loads(path.read_text())
    config['camera_ids'][next(iter(config['camera_ids']))]=None
    path.write_text(json.dumps(config))
    with pytest.raises(ValueError,match='物理通道'):
        create_session(unbound_root,bound_group,mode='hardware',sessions=tmp_path/'rejected')


def test_stationary_gate_uses_measured_history(tmp_path):
    motion=MotionService(tmp_path,{},[]);now=time.monotonic_ns()
    for i in range(120):
        motion.history.append(dict(host_ns=now-(119-i)*10_000_000,position=[0.]*4,velocity=[0.]*4,pose=[0.]*3,twist=[0.]*3))
    assert motion.stationary() is not None
    motion.history[-1]['velocity'][0]=.01
    assert motion.stationary() is not None
    motion.history[-1]['velocity'][0]=.0201
    assert motion.stationary() is None
    motion.history[-1]['velocity'][0]=0
    motion.history[-1]['pose'][0]=.002
    assert motion.stationary() is None
    motion.error=RuntimeError('feedback stopped')
    with pytest.raises(RuntimeError,match='SDK control failed'):motion.check()


def test_sdk_close_is_confirmed_and_failure_not_hidden(tmp_path):
    motion=MotionService(tmp_path,{},[]);motion.robot=Mock();motion.session=SdkSession(motion.robot)
    motion.close();assert motion.closed
    motion.robot.stop.assert_called_once();motion.robot.close.assert_called_once()
    motion=MotionService(tmp_path,{},[]);motion.robot=Mock();motion.session=SdkSession(motion.robot);motion.robot.stop.side_effect=RuntimeError('hold refused');motion.native_move=Mock()
    with pytest.raises(RuntimeError,match='hold refused'):motion.close()
    assert not motion.closed
    motion.native_move.close.assert_called_once()
    motion.robot.close.assert_called_once()


def test_hardware_stop_signals_owner_and_requires_receipt(tmp_path):
    job=object.__new__(HardwareJob);job.process=Mock();job.process.poll.return_value=None;job.receipt=tmp_path/'shutdown.json'
    with pytest.raises(RuntimeError,match='回执'):job.stop()
    job.process.terminate.assert_called_once();job.process.kill.assert_not_called()
    job.receipt.write_text('{"closed":true}')
    job.stop()


class FakeMotion:
    """Instant ideal feedback, explicitly not physics/hardware validation."""
    instances=[]
    def __init__(self,directory,nominal,plan,*,interface,arrival_tolerance=None):
        assert interface == "eth0"
        self.checked_plan = plan
        self.arrival_tolerance = arrival_tolerance
        self.lock=threading.RLock();self.history=[];self.q=np.array(plan[0]['q_rad']);self.pose=np.zeros(3);self.closed=False;self.base_target=None
        self.aligner=SimpleNamespace(status=lambda:dict(ready=True),at_exposure=lambda *a,**k:(self.q,dict(method='one_way_estimate',mapping_verified=False)))
        self.instances.append(self)
    def __enter__(self):return self
    def __exit__(self,*a):self.closed=True
    def check(self):return dict(position=self.q.tolist(),pose=self.pose.tolist(),source_domain=dict(clock_id='device',odom_epoch=0,odom_frame='odom',base_frame='base_link'))
    def stationary(self,seconds=1):return time.monotonic_ns()-int(seconds*1e9),time.monotonic_ns()
    def base_arrived(self,target):return np.array_equal(self.check()["pose"],target)
    def park_wheels(self):pass
    def release_wheels(self):pass
    def wheels_parked(self):return True
    def wheels_released(self):return True
    def move_base(self,target):self.pose=np.array(target)
    def move_joints(self,q):self.q=np.array(q);return 0


@pytest.fixture
def preview_feedback(monkeypatch):
    from eno_calibration.adapters.sdkpy import capture_worker as module

    class Feedback:
        def __enter__(self):
            return self

        def __exit__(self, *_):
            self.close()

        def stationary_status(self):
            now = time.monotonic_ns()
            return (now-1_000_000_000, now), '底盘和腰部已连续停稳'

        def request_stop(self):
            pass

        def close(self):
            self.closed = True

    feedback = Feedback()
    monkeypatch.setattr(module, 'PreviewFeedback', lambda *_: feedback)
    monkeypatch.setattr(module, 'PREVIEW_EXPOSURE_WARMUP_S', 0.)
    return feedback


@pytest.mark.parametrize('timed_out_poses', [0, 1, 6])
def test_complete_96_capture_orchestration_and_cancel(tmp_path,monkeypatch,timed_out_poses,preview_feedback):
    from eno_calibration.adapters.sdkpy import capture_worker as module
    import stark_telemetry
    recordings=[]
    monkeypatch.setattr(stark_telemetry,'configure_default',lambda *a,**kw:recordings.append(kw['output_parent']))
    monkeypatch.setattr(module,'MotionService',FakeMotion)
    # EEPROM boundary is tested separately; this fixture replaces camera acquisition.
    monkeypatch.setattr(module.Capture,'prepare_intrinsics',lambda self:None)
    class Cameras:
        def __init__(self,*a):pass
        def __enter__(self):return self
        def __exit__(self,*a):pass
    monkeypatch.setattr(module,'SdkCameraGroup',Cameras)
    # This test replaces image acquisition; video ownership is tested separately.
    monkeypatch.setattr(module,'VideoPreview',lambda cameras,*args,**kw:nullcontext(cameras))
    capture=Capture(ROOT,'rear',tmp_path/'preview',tmp_path/'dataset')
    monkeypatch.setattr(capture,'lock_camera_exposure',lambda *_:time.monotonic_ns()-150_000_000)
    alignment=[]
    monkeypatch.setattr(capture,'align_first_station',lambda *args:alignment.append('before_capture'))
    # Only movement timing and camera/detector boundaries are faked. Acquisition,
    # exposure checks, observation persistence and station sequencing are real.
    phases=[]
    def wait(m,c,predicate,phase,timeout=90):capture.check(m,phase);phases.append(phase)
    monkeypatch.setattr(capture,'wait',wait)
    monkeypatch.setattr(capture.publisher,'publish',lambda *a:None)
    original = {r['id']: r for r in capture.plan}
    timeout_ids = [r['id'] for r in capture.plan[:8]][8-timed_out_poses:]
    capture_one = capture.capture_one

    def capture_with_timeouts(motion, cameras, row, anchor):
        if row['id'] in timeout_ids:
            raise module.SampleCaptureTimeout('injected image timeout')
        return capture_one(motion, cameras, row, anchor)

    monkeypatch.setattr(capture, 'capture_one', capture_with_timeouts)
    corner_grid = [[100 + col * 20, 100 + row * 20] for row in range(8) for col in range(11)]
    image_calls = []
    def images(c):
        first=time.monotonic_ns()-80_000_000
        stamps=[first+i*20_000_000 for i in range(4)]
        image_calls.append(stamps)
        shift = len(capture.observations['frames']) * .1
        points = [[x+shift, y] for x, y in corner_grid]
        timing = dict(exposure_to_read_ms=dict(zip(capture.config['camera_ids'], [80., 60., 40., 20.])))
        return dict(id='test',frame_read_timing=timing,cameras={n:dict(accepted=True,pixels=points,object_points=[],
                    exposure_monotonic_ns=stamp,sensor_timestamp_us=stamp//1000,
                    corner_quality=dict(spacing_p10_px=20., margin_px=100.))
                    for n,stamp in zip(capture.config['camera_ids'],stamps)}),{}
    monkeypatch.setattr(capture,'read_images',images)
    start=tmp_path/'start_capture.json'
    start.write_text(json.dumps(dict(after_monotonic_ns=time.monotonic_ns()-200_000_000)))
    capture.run(start)
    assert recordings==[capture.dataset/'telemetry']
    saved=json.loads((capture.dataset/'observations.json').read_text())
    assert alignment==['before_capture']
    expected_missing = timeout_ids[5:]
    assert saved['complete'] is (not expected_missing)
    assert len(saved['frames']) == 96-len(expected_missing)
    assert len(image_calls) == module.PREVIEW_STARTUP_BUNDLES + 3 + len(saved['frames'])
    assert saved['missing_planned_ids'] == expected_missing
    assert [v['pose_id'] for v in saved['skipped_attempts']] == timeout_ids
    replacements = [r for r in saved['frames'] if 'replaces_planned_id' in r]
    assert [r['replaces_planned_id'] for r in replacements] == timeout_ids[:5]
    assert all(r['split'] == original[r['replaces_planned_id']]['split'] for r in replacements)
    reserve_plan = json.loads((capture.dataset/'reserve_plan.json').read_text())
    assert len(reserve_plan) == 12 and all(len(rows) == 5 for rows in reserve_plan.values())
    assert len(FakeMotion.instances[-1].checked_plan) == 96+60
    assert FakeMotion.instances[-1].arrival_tolerance == module.STATION_ARRIVAL_TOLERANCE
    assert len({r['board_id'] for r in saved['frames']})==12
    assert sum(p.startswith('底盘移动') for p in phases)==12
    assert all({'accepted','pixels','object_points','exposure_monotonic_ns','sensor_timestamp_us'} <= set(c) for f in saved['frames'] for c in f['cameras'].values())
    for station_id in range(12):
        station = [f for f in saved['frames'] if f['board_id'] == station_id]
        for index, rec in enumerate(station):
            quality = rec['capture_quality']
            assert quality['station_reference_id'] == station[0]['id']
            assert quality['exposure_skew_ms'] == 60.
            assert list(quality['exposure_to_read_ms'].values()) == [80., 60., 40., 20.]
            assert quality['joint_span_rad'] == [0.] * 4
            assert quality['chassis_corner_drift']['chassis_left']['rms_px'] == pytest.approx(index * .1)
            assert rec['cameras']['chassis_left']['corner_quality']['spacing_p10_px'] == 20
    assert not (capture.dataset/'images').exists()
    assert not (capture.dataset/'joint_feedback.jsonl').exists()
    assert json.loads((capture.dataset/'shutdown.json').read_text())['closed']
    cancelled=Capture(ROOT,'rear',tmp_path/'preview2',tmp_path/'cancelled');cancelled.stop=True
    monkeypatch.setattr(cancelled,'wait',lambda m,c,predicate,phase,timeout=90:cancelled.check(m,phase))
    with pytest.raises(InterruptedError):cancelled.run(tmp_path/'not_requested.json')
    assert not json.loads((cancelled.dataset/'observations.json').read_text())['complete']
    assert json.loads((cancelled.dataset/'shutdown.json').read_text())['closed']


@pytest.mark.parametrize('lock_succeeds', [True, False])
def test_preview_handoff_keeps_one_camera_owner_and_waits_for_new_exposures(tmp_path,monkeypatch,lock_succeeds,preview_feedback):
    import stark_telemetry
    from eno_calibration.adapters.sdkpy import capture_worker as module

    capture=Capture(ROOT,'front',tmp_path/'preview',tmp_path/'dataset')
    start=tmp_path/'start_capture.json'
    order=[]
    monkeypatch.setattr(capture,'prepare_intrinsics',lambda:None)
    monkeypatch.setattr(stark_telemetry,'configure_default',lambda *a,**kw:None)
    class Cameras:
        group=object()
        def __enter__(self):order.append('camera opened');return self
        def __exit__(self,*a):order.append('camera closed')
    cameras=Cameras()
    monkeypatch.setattr(module,'SdkCameraGroup',lambda *args:cameras)
    monkeypatch.setattr(module,'VideoPreview',lambda device,*args,**kw:nullcontext(device))
    after=time.monotonic_ns()-10_000_000
    verified=after-10_000_000
    exposures=iter([verified-3,verified-2,verified-1,verified+1,after-1,after+1,after+1,after+2,after+3])

    def lock(device, camera_ids, *, cancelled):
        assert device is cameras.group and order==['camera opened']
        assert camera_ids==capture.config['camera_ids'] and not cancelled()
        assert capture.publisher.preview and not start.exists()
        order.append('exposure lock')
        if not lock_succeeds:
            raise TimeoutError('manual exposure not confirmed')
        return dict(mode='manual', verified_monotonic_ns=verified, cameras={})

    def frames(device):
        assert device is cameras
        stamp=next(exposures)
        if capture.publisher.preview:
            assert not start.exists()
            if capture.locked_after_ns is not None:
                assert order==['camera opened','exposure lock']
                start.write_text(json.dumps(dict(after_monotonic_ns=after)))
                order.append('start requested')
            else:
                assert order==['camera opened']
        else:
            assert order==['camera opened','exposure lock','start requested']
        return dict(cameras={name:dict(accepted=True,exposure_monotonic_ns=stamp)
                            for name in capture.config['camera_ids']}),{}
    def before_motion(*args,**kwargs):
        assert next(exposures,None) is None
        assert not capture.publisher.preview
        assert preview_feedback.closed
        order.append('motion boundary')
        raise RuntimeError('stop before control')
    monkeypatch.setattr(capture,'read_images',frames)
    monkeypatch.setattr(module,'lock_exposure',lock)
    monkeypatch.setattr(module,'MotionService',before_motion)
    if lock_succeeds:
        with pytest.raises(RuntimeError,match='stop before control'):
            capture.run(start)
        assert order==['camera opened','exposure lock','start requested','motion boundary','camera closed']
        assert json.loads((capture.dataset/'camera_exposure.json').read_text())['verified_monotonic_ns']==verified
    else:
        with pytest.raises(TimeoutError,match='manual exposure not confirmed'):
            capture.run(start)
        assert order==['camera opened','exposure lock','camera closed']
        assert not (capture.dataset/'camera_exposure.json').exists()
    assert json.loads((capture.dataset/'shutdown.json').read_text())['closed']
    assert not capture.observations['frames']


@pytest.mark.parametrize("recover", [True, False])
def test_preview_startup_retries_incomplete_stream(tmp_path, monkeypatch, recover):
    from eno_calibration.adapters.sdkpy import capture_worker as module

    capture = Capture(ROOT, 'front', tmp_path/'preview', tmp_path/'dataset')
    start = tmp_path/'start_capture.json'
    events = []
    attempts = 0
    now = 0
    after = 0

    def advance(_):
        nonlocal now
        now += 1

    monkeypatch.setattr(module, 'time', SimpleNamespace(
        monotonic=lambda: now, monotonic_ns=lambda: now*1_000_000_000, sleep=advance))
    monkeypatch.setattr(module, 'VideoPreview', lambda device, *args, **kw: nullcontext(device))

    class Cameras:
        def __init__(self, _):
            self.frames = 0

        def __enter__(self):
            nonlocal attempts
            attempts += 1
            events.append(('opened', attempts))
            assert capture.last_bundle_stamps is None
            assert capture.publisher.streak == 0
            return self

        def __exit__(self, *_):
            events.append(('closed', attempts))

    def frames(device):
        nonlocal after
        device.frames += 1
        capture.last_bundle_stamps = (1,)
        if attempts == 2 and recover:
            if device.frames == 3:
                after = now*1_000_000_000
                start.write_text(json.dumps(dict(after_monotonic_ns=after)))
            return {}, {}
        if device.frames == 1:
            capture.publisher.streak = 1
            return {}, {}
        return None

    monkeypatch.setattr(module, 'SdkCameraGroup', Cameras)
    monkeypatch.setattr(capture, 'read_images', frames)
    monkeypatch.setattr(capture, 'lock_camera_exposure', lambda *_: now*1_000_000_000)
    if recover:
        with capture.open_preview(start, lambda *_: None) as (device, requested_after):
            assert events == [('opened', 1), ('closed', 1), ('opened', 2)]
            assert capture.video is device
            assert requested_after == after > 0
            assert not capture.publisher.preview
        assert events[-1] == ('closed', 2)
    else:
        with pytest.raises(TimeoutError, match=r'相机已尝试开流 3 次.*收到 1 组完整画面') as failure:
            with capture.open_preview(start, lambda *_: None):
                pytest.fail('A preview missing camera frames cannot enter capture')
        assert events == [(event, attempt) for attempt in (1, 2, 3) for event in ('opened', 'closed')]
        assert failure.value.__suppress_context__
        assert failure.value.__context__.__context__ is None
        assert not start.exists()
    assert capture.video is None


def test_station_drift_is_record_only(tmp_path,monkeypatch):
    c=Capture(ROOT,'rear',tmp_path/'preview',tmp_path/'dataset');m=FakeMotion(tmp_path,{},c.plan,interface="eth0")
    m.pose[0]=.01;m.pose[2]=.003
    def reached_image_read(*args):raise InterruptedError('reached image acquisition')
    monkeypatch.setattr(c,'read_images',reached_image_read)
    with pytest.raises(InterruptedError,match='reached image acquisition'):
        c.capture_one(m,None,c.plan[0],np.zeros(3))
    report=json.loads((c.dataset/'station_drift.json').read_text())
    assert report['translation_exceeded'] and report['yaw_exceeded']
    assert report['translation_m']==pytest.approx(.01)
    assert report['yaw_rad']==pytest.approx(.003)
    assert report['enforced'] is False
    assert not c.observations['frames']


def test_unstable_pose_has_bounded_sampling_wait(tmp_path, monkeypatch):
    from eno_calibration.adapters.sdkpy import capture_worker as module

    c = Capture(ROOT,'front',tmp_path/'preview',tmp_path/'dataset')
    motion = FakeMotion(tmp_path,{},c.plan,interface='eth0')
    monkeypatch.setattr(motion, 'stationary', lambda: None)
    monkeypatch.setattr(c, 'check', lambda *_: None)
    monkeypatch.setattr(c, 'read_images', lambda *_: pytest.fail('Unstable pose requested images'))
    clock = [0.]
    monkeypatch.setattr(module, 'time', SimpleNamespace(
        monotonic=lambda: clock[0], sleep=lambda dt: clock.__setitem__(0,clock[0]+dt)))

    with pytest.raises(module.SampleCaptureTimeout, match='等待实测停稳'):
        c.capture_one(motion, None, c.plan[0], np.zeros(3))
    assert clock[0] == pytest.approx(module.POSE_CAPTURE_TIMEOUT_S, abs=.021)


@pytest.mark.parametrize('settled', [True, False])
def test_sampling_timeout_continues_only_after_measured_standstill(tmp_path, monkeypatch, settled):
    from eno_calibration.adapters.sdkpy import capture_worker as module

    capture = Capture(ROOT, 'rear', tmp_path/'preview', tmp_path/'dataset')
    rows = capture.plan[:8]
    timed_out = {row['id'] for row in rows[-3:-1]}
    motion = FakeMotion(tmp_path, {}, rows, interface='eth0')
    clock = [0.]
    monkeypatch.setattr(module, 'time', SimpleNamespace(
        monotonic=lambda: clock[0], sleep=lambda dt: clock.__setitem__(0, clock[0]+dt)))
    monkeypatch.setattr(capture, 'check', lambda m, phase: m.check())
    moved = []

    def move(m, cameras, row):
        moved.append(row['id'])
        m.move_joints(row['q_rad'])
        if row['id'] in timed_out:
            m.q[3] -= .025

    measured_standstill = motion.stationary
    monkeypatch.setattr(motion, 'stationary',
                        lambda: measured_standstill() if settled else None)
    collected = []
    capture_one = capture.capture_one

    def sample(m, cameras, row, anchor):
        if row['id'] in timed_out:
            capture_one(m, cameras, row, anchor)
        collected.append(row['id'])

    monkeypatch.setattr(capture, 'move_waist', move)
    monkeypatch.setattr(capture, 'capture_one', sample)
    monkeypatch.setattr(capture, 'read_images', lambda *_: pytest.fail('Off-target pose requested images'))
    reserves = capture.reserve_plan[rows[0]['board_id']]
    if not settled:
        with pytest.raises(TimeoutError, match='跳过超时姿态前确认停稳'):
            capture.capture_station(motion, None, rows, reserves, np.zeros(3))
        assert moved == [r['id'] for r in rows[:6]]
        return

    capture.capture_station(motion, None, rows, reserves, np.zeros(3))
    assert moved[:8] == [r['id'] for r in rows]
    assert collected[-3:] == [rows[-1]['id'], reserves[0]['id'], reserves[1]['id']]
    skipped = capture.observations['skipped_attempts']
    assert {sample['pose_id'] for sample in skipped} == timed_out
    assert all(sample['max_joint_error_rad'] == pytest.approx(.025) for sample in skipped)


@pytest.mark.parametrize('follows_correction', [True, False])
def test_small_stationary_tracking_error_uses_one_bounded_correction(tmp_path, monkeypatch, follows_correction):
    from eno_calibration.adapters.sdkpy import capture_worker as module

    capture = Capture(ROOT, 'rear', tmp_path/'preview', tmp_path/'dataset')
    row = capture.plan[0]
    motion = FakeMotion(tmp_path, {}, [row], interface='eth0')
    target = np.asarray(row['q_rad'])
    bias = np.array([0., 0., 0., -.012])
    motion.q = target + bias
    clock = [100.]
    started = clock[0]

    def now_ns():
        return round(clock[0]*1e9)

    monkeypatch.setattr(module, 'time', SimpleNamespace(
        monotonic=lambda: clock[0], monotonic_ns=now_ns,
        sleep=lambda dt: clock.__setitem__(0, clock[0]+dt)))
    monkeypatch.setattr(capture, 'check', lambda *_: None)
    monkeypatch.setattr(capture.publisher, 'publish', lambda *_: None)
    monkeypatch.setattr(motion, 'stationary', lambda seconds=1.: (now_ns()-round(seconds*1e9), now_ns()))
    commands = []

    def move(q):
        commands.append(q)
        if follows_correction:
            motion.q = q + bias
        return 2.

    def images(_):
        assert follows_correction and now_ns() >= round((started + 3.)*1e9)
        stamp = now_ns() - 50_000_000
        return dict(cameras={name: dict(accepted=True, pixels=[[100., 100.]], object_points=[],
                                       exposure_monotonic_ns=stamp, sensor_timestamp_us=stamp//1000)
                             for name in capture.config['camera_ids']}), {}

    monkeypatch.setattr(motion, 'validate_q', lambda _: None, raising=False)
    monkeypatch.setattr(motion, 'move_joints', move)
    monkeypatch.setattr(capture, 'read_images', images)
    if follows_correction:
        capture.capture_one(motion, None, row, np.zeros(3))
        saved, = capture.observations['frames']
        assert saved['capture_quality']['max_joint_target_error_rad'] == pytest.approx(.003)
        np.testing.assert_allclose(saved['q_rad'], target + [0., 0., 0., -.003])
    else:
        with pytest.raises(module.SampleCaptureTimeout, match='腰部实测位置未进入目标容差'):
            capture.capture_one(motion, None, row, np.zeros(3))
        assert clock[0] - started == pytest.approx(module.POSE_CAPTURE_TIMEOUT_S, abs=.021)
    command, = commands
    np.testing.assert_allclose(command, target + [0., 0., 0., .009])
    correction, = capture.observations['waist_corrections']
    assert correction['pose_id'] == row['id']


def test_capture_attempt_propagates_control_timeout(tmp_path, monkeypatch):
    c = Capture(ROOT,'front',tmp_path/'preview',tmp_path/'dataset')
    monkeypatch.setattr(c, 'move_waist', lambda *_: None)
    monkeypatch.setattr(c, 'capture_one', Mock(side_effect=TimeoutError('Control interval exceeded 50 ms')))

    with pytest.raises(TimeoutError, match='Control interval exceeded'):
        c.attempt_pose(None, None, c.plan[0], np.zeros(3))
    assert not c.observations['skipped_attempts']


def test_capture_retries_one_reused_sensor_frame_without_saving_it(tmp_path, monkeypatch):
    c = Capture(ROOT, 'front', tmp_path/'preview', tmp_path/'dataset')
    motion = FakeMotion(tmp_path, {}, c.plan, interface='eth0')
    monkeypatch.setattr(c.publisher, 'publish', lambda *args: None)
    points = [[100+col*20, 100+row*20] for row in range(8) for col in range(11)]
    sensor_stamps = [(100,100,100,100), (101,100,101,101), (102,102,102,102)]
    attempts = iter(sensor_stamps)

    def read_images(_):
        stamp = time.monotonic_ns() - 100_000_000
        return dict(cameras={
            name: dict(accepted=True, pixels=points, object_points=[],
                       exposure_monotonic_ns=stamp, sensor_timestamp_us=sensor_stamp)
            for name, sensor_stamp in zip(c.config['camera_ids'], next(attempts))
        }), {}

    monkeypatch.setattr(c, 'read_images', read_images)
    for row in c.plan[:2]:
        motion.move_joints(row['q_rad'])
        c.capture_one(motion, None, row, np.zeros(3))
    saved = json.loads((c.dataset/'observations.json').read_text())['frames']
    assert len(saved) == 2
    assert [tuple(v['sensor_timestamp_us'] for v in row['cameras'].values())
            for row in saved] == [sensor_stamps[0], sensor_stamps[2]]


def test_adapter_motor_commands_match_shared_move_task(tmp_path):
    from stark_sdk_py.control.mobile_base_control.mobile_base_post_processor import MobileBaseCommandProcessor,MobileBasePostProcessConfig
    from eno_calibration.adapters.sdkpy.move_to_pose import MoveToPose
    cfg=json.loads(source_config().read_text())['controllers']['mobile_base']
    config=MobileBasePostProcessConfig.from_controller_config(cfg)
    now=time.monotonic_ns()
    motors=SimpleNamespace(sequence=1,published_monotonic_ns=now,position=np.zeros(8),velocity=np.zeros(8))
    raw=SimpleNamespace(joints=motors,imu_states=[])
    observed=SimpleNamespace(sequence=1,source_time_ns=1_000_000,received_unix_ns=time.time_ns(),published_monotonic_ns=now,position=np.zeros(4),velocity=np.zeros(4))
    waist=SimpleNamespace(get_state=lambda:observed,set_positions=lambda *a,**kw:None)
    odom=SimpleNamespace(epoch=0,frame_revision=0,stamp_s=1.,pose_xyyaw=np.zeros(3),twist_xywz=np.zeros(3))
    actual=[]
    measured=SimpleNamespace(position=np.r_[np.zeros(4),[2.,3.,4.,5.]],velocity=np.r_[[.11,.12,.13,.14],np.zeros(4)])
    base=SimpleNamespace(refresh_state=lambda:None,get_feedback=lambda:raw,get_state=lambda:measured,
                         odometry=SimpleNamespace(get_state=lambda:odom),set_steer_and_wheel=lambda s,w,**kw:actual.append((s,w)))
    m=MotionService(tmp_path,{},[]);m.processor=MobileBaseCommandProcessor(config);m.aligner=Mock();m.joint=JointCommandBridge(waist,4)
    from eno_calibration.adapters.sdkpy.parking import WheelParking
    m.parking=WheelParking(config,sdk_root()/cfg['urdf_path'],JointTrajectory)
    refdir=tmp_path/'reference';refdir.mkdir()
    ref=MoveToPose(refdir,config);m.native_move=MoveToPose(tmp_path,config)
    observe=m.native_move.runtime.observe
    def checked_observe(p,v,s,w,t):
        np.testing.assert_array_equal(list(s),np.r_[measured.position[:4],measured.velocity[:4]])
        np.testing.assert_array_equal(list(w),measured.velocity[4:])
        return observe(p,v,s,w,t)
    m.native_move.runtime.observe=checked_observe
    m.odometry_service=Mock();m.odometry_service.read.side_effect=lambda b,n:SimpleNamespace(pose=odom.pose_xyyaw,velocity=odom.twist_xywz,stamp=odom.stamp_s,clock_id="device",odom_epoch=0,odom_frame="odom",base_frame="base_link")
    try:
        ref.reset(np.zeros(4))
        for i in range(500):
            target=([.1,.05,0.] if i<150 else [-.1,.05,.1] if i<350 else None)
            m.base_target=None if target is None else np.array(target)
            odom.stamp_s=1+i*.01;now=time.monotonic_ns();motors.published_monotonic_ns=now;observed.published_monotonic_ns=now;m.heartbeat=time.monotonic()
            expected=ref.step(np.zeros(3),np.zeros(3),np.zeros(8),np.zeros(4),target,odom.stamp_s,.01)
            m._tick(SimpleNamespace(dt=.01),base,waist)
            np.testing.assert_allclose(actual[-1][0],expected.steer_positions,atol=1e-13)
            np.testing.assert_allclose(actual[-1][1],expected.wheel_velocities,atol=1e-13)
        motors.published_monotonic_ns-=1_000_000_000
        with pytest.raises(TimeoutError,match='Stale motor'):m._tick(SimpleNamespace(dt=.01),base,waist)
        with pytest.raises(TimeoutError,match='50 ms'):m._tick(SimpleNamespace(dt=.06),base,waist)
    finally:ref.close();m.close()


def test_relative_stations_reproduce_frozen_sim_reference():
    # Truth is used exclusively by this test, never imported by hardware code.
    for group in ['front','rear']:
        plan=json.loads((ROOT/'configs'/group/'plan.json').read_text())
        truth=json.loads((ROOT/'assets/simulation'/group/'checkerboard/dataset/truth.json').read_text())
        roots={r['board_id']:np.array(truth['world_from_base_root'][r['id']]) for r in plan}
        first=roots[0]
        targets=station_targets(plan,[*first[:2,3],np.arctan2(first[1,0],first[0,0])],group)
        for key,T in roots.items():
            reference=np.array([*T[:2,3],np.arctan2(T[1,0],T[0,0])])
            np.testing.assert_allclose(targets[key][:2],reference[:2],atol=1e-14)
            # +pi and -pi denote the same physical heading.
            error=targets[key][2]-reference[2]
            assert abs(np.arctan2(np.sin(error),np.cos(error)))<1e-14


class LoadedRobot:
    """Stands in for the SDK Robot: records how it was loaded, never touches hardware."""
    loads=[]
    def __init__(self,controllers):
        self.controllers=controllers;self.order=[]
        self.stop=lambda:self.order.append('stop');self.close=lambda:self.order.append('close')
    def get_base_controller(self,name='mobile_base'):return object()
    def get_advanced_mobile_base_controller(self):return None
    def get_advanced_waist_controller(self,name='waist'):return object()


def patch_loader(monkeypatch,loads):
    import stark_sdk_py.robot as sdk_robot,stark_telemetry
    from eno_calibration.adapters.sdkpy import move_to_pose
    # SDK configuration/cleanup must not require a compiled motion task.
    # The real native path is exercised by the separate command-equivalence test.
    monkeypatch.setattr(move_to_pose,'MoveToPose',lambda *args,**kwargs:Mock())
    robots=[]
    def load(file_path,*args,**kwargs):
        loads.append((args,kwargs,json.loads(Path(file_path).read_text())))
        robots.append(LoadedRobot(list(loads[-1][2]['controllers'])));return robots[-1]
    monkeypatch.setattr(sdk_robot.Robot,'load_from_config',load)
    monkeypatch.setattr(sdk_robot,'LOW_LATENCY_ENABLED',True)
    monkeypatch.setattr(stark_telemetry,'configure',lambda **k:None)
    return robots,sdk_robot


@pytest.mark.parametrize('simulation',[False,True])
def test_motion_loads_sdk_exactly_as_before_and_failed_enter_closes_session(tmp_path,monkeypatch,simulation):
    loads=[];robots,sdk_robot=patch_loader(monkeypatch,loads)
    motion=MotionService(tmp_path,{},[],simulation=simulation)
    with pytest.raises(RuntimeError,match='Expected SDK advanced base and waist'):motion.__enter__()
    (args,kwargs,loaded),=loads
    assert args==() and kwargs=={'network_interface':('lo' if simulation else 'eth0'),'load_visualizers':False,'odometry_network_correction':None}
    assert list(loaded['controllers'])==['mobile_base','waist']
    assert loaded['controllers']['mobile_base']['type']=='advanced_mobile_base'
    assert (loaded.get('mode')=='sim')==simulation
    assert sdk_robot.LOW_LATENCY_ENABLED is (not simulation)
    assert (tmp_path/'sdk_control_config.json').is_file() and not (tmp_path/'sdk_controllers.json').exists()
    assert robots[0].order==['stop','close'] and motion.closed and motion.session.closed


def test_motion_close_stops_before_closing_session_once(tmp_path,monkeypatch):
    loads=[];robots,_=patch_loader(monkeypatch,loads)
    motion=MotionService(tmp_path,{},[])
    with pytest.raises(RuntimeError):motion.__enter__()
    motion.close();assert robots[0].order==['stop','close']

def test_control_deadline_retains_previous_callback_and_gap(tmp_path):
    motion = MotionService(tmp_path, {}, [])
    now = time.monotonic_ns()
    motion.last_tick_timing = (now - 55_000_000, now - 54_000_000, 400_000)
    with pytest.raises(TimeoutError, match='Control interval exceeded 50 ms'):
        motion._tick(SimpleNamespace(dt=.057), None, None)
    event, = motion.deadlines
    assert event['previous_calibration_callback_wall_ms'] == 1.
    assert event['previous_calibration_callback_cpu_ms'] == .4
    assert event['gap_after_calibration_callback_ms'] >= 54.


def test_preflight_uses_same_sdk_sensor_discovery_as_capture(monkeypatch,bound_group):
    from stark_sdk_py.media.cameras import CameraSet
    from stark_sdk_py.media.argus_camera import ArgusCameraGroup
    from eno_calibration.adapters.sdkpy import preflight
    from eno_calibration.adapters.sdkpy import intrinsics
    monkeypatch.setattr(intrinsics,'resolve',lambda config,*,cache_path:(
        config,dict(loaded_from='cache',cache_file=str(cache_path))))
    seen=[]
    def probe(cameras):
        seen.append(cameras)
        return [SimpleNamespace(stream_id=s.id,sensor_id=i+10) for i,s in enumerate(cameras.argus)]
    monkeypatch.setattr(CameraSet,'argus_configs',probe)
    monkeypatch.setattr(ArgusCameraGroup,'start',lambda _:pytest.fail('Preflight must not start capture'))
    report=preflight.inspect(ROOT,bound_group)
    assert len(seen)==1
    assert report['sensor_ids']=={s.id:i+10 for i,s in enumerate(seen[0].argus)}
    assert report['intrinsics']==dict(loaded_from='cache',cache_file=str(intrinsics.cache_file(bound_group)))


def test_preflight_reports_missing_native_query_symbol(monkeypatch,bound_group):
    from stark_sdk_py.media.cameras import CameraSet
    from eno_calibration.adapters.sdkpy import preflight
    def probe(_):raise OSError('libstk_cam does not export stk_cam_list_sensor_name')
    monkeypatch.setattr(CameraSet,'argus_configs',probe)
    report=preflight.inspect(ROOT,bound_group)
    assert not report['preview_ready'] and not report['sensor_ids']
    assert any('stk_cam_list_sensor_name' in issue for issue in report['preview_issues'])


def test_incompatible_telemetry_fails_before_any_controller_opens(tmp_path,monkeypatch):
    import stark_telemetry
    from eno_calibration.adapters.sdkpy import preflight
    from eno_sdkpy.session import SdkSession
    from stark_sdk_py.media.cameras import CameraSet
    monkeypatch.setattr(CameraSet,'argus_configs',lambda _:[])
    monkeypatch.setattr(stark_telemetry,'record_odometry',None,raising=False)
    monkeypatch.setattr(SdkSession,'open',lambda *a,**kw:pytest.fail('opened control'))
    with pytest.raises(RuntimeError,match='record_odometry'):
        MotionService(tmp_path,{},[],simulation=True).__enter__()
    report=preflight.inspect(ROOT,'rear')
    assert not report['calibration_ready']
    assert any('record_odometry' in issue for issue in report['calibration_issues'])


def test_motion_interface_override_and_empty_rejection(tmp_path,monkeypatch):
    loads=[];patch_loader(monkeypatch,loads)
    motion=MotionService(tmp_path,{},[],interface='enp1s0')
    with pytest.raises(RuntimeError,match='Expected SDK advanced base and waist'):
        motion.__enter__()
    assert loads[0][1]['network_interface']=='enp1s0'
    assert all(c['network_interface']=='enp1s0' for c in loads[0][2]['controllers'].values())
    with pytest.raises(ValueError,match='network interface'):
        MotionService(tmp_path,{},[],interface='')


def test_capture_failure_publishes_original_error(tmp_path,monkeypatch):
    import sys
    from eno_calibration.adapters.sdkpy import capture_worker as worker
    capture=Mock()
    capture.run.side_effect=RuntimeError('DDS requires explicit network interface')
    monkeypatch.setattr(worker,'Capture',lambda *args:capture)
    monkeypatch.setattr(worker.signal,'signal',lambda *args:None)
    monkeypatch.setattr(sys,'argv',['capture','--root',str(ROOT),'--group','rear',
        '--publish',str(tmp_path/'preview'),'--dataset',str(tmp_path),
        '--start-file',str(tmp_path/'start_capture.json')])
    with pytest.raises(RuntimeError,match='DDS requires'):
        worker.main()
    assert json.loads((tmp_path/'error.json').read_text())['error']== 'RuntimeError: DDS requires explicit network interface'


def test_expired_camera_bundle_is_dropped_without_detection(tmp_path,monkeypatch):
    from eno_calibration.adapters.sdkpy import capture_worker as worker
    c=Capture(ROOT,'rear',tmp_path/'preview',tmp_path/'dataset')
    c.bridge=Mock(offset=0,paired_at=1,generation=0)
    c.bridge.convert.side_effect=ValueError('stale exposure')
    cameras=Mock()
    cameras.read_bundle.return_value=SimpleNamespace(metadata={'sensor_timestamp_us':{n:1 for n in c.config['camera_ids']}})
    monkeypatch.setattr(worker,'detect',lambda *a:pytest.fail('Invalid frame must not be detected'))
    assert c.read_images(cameras) is None
    assert json.loads((c.dataset/'camera_clock_rejection.json').read_text())['reason']=='stale exposure'
    assert not c.observations['frames']


@pytest.mark.parametrize(('spacing','left','reason'), [
    (20., 100., 'accepted'),
    (10., 100., 'board_too_small'),
    (20., 5., 'corner_margin_too_small'),
])
def test_native_image_corner_quality_controls_acceptance(tmp_path, monkeypatch, spacing, left, reason):
    from eno_calibration.adapters.sdkpy import capture_worker as worker

    c = Capture(ROOT, 'front', tmp_path/'preview', tmp_path/'dataset')
    names = list(c.config['camera_ids'])
    image = np.zeros((480,640,3), dtype=np.uint8)
    bundle = SimpleNamespace(images={name: image for name in names},
                             metadata={'sensor_timestamp_us': dict.fromkeys(names, 1)})
    cameras = SimpleNamespace(read_bundle=lambda: bundle)
    c.rectify = {name: SimpleNamespace(size=(640,480), maps=(None,None)) for name in names}
    c.bridge = SimpleNamespace(sample=lambda: None, convert=lambda stamp: stamp * 1000)
    monkeypatch.setattr(c.publisher, 'publish', lambda *args: None)
    monkeypatch.setattr(worker.cv2, 'remap', lambda raw, *args: raw)
    corners = np.array([[left + spacing * col, 100 + spacing * row] for row in range(8) for col in range(11)])
    monkeypatch.setattr(worker, 'detect', lambda gray: (corners, {'reason':'accepted'}))

    record, _ = c.read_images(cameras)
    for sample in record['cameras'].values():
        assert sample['reason'] == reason
        assert sample['accepted'] is (reason == 'accepted')
        assert sample['corner_quality']['spacing_p10_px'] == spacing
        assert len(sample['pixels']) == (88 if reason == 'accepted' else 0)


@pytest.mark.parametrize('initially_enabled',[True,False])
def test_capture_gc_scope_restored_after_control_start_failure(tmp_path,monkeypatch,initially_enabled,preview_feedback):
    import gc
    import stark_telemetry
    monkeypatch.setattr(stark_telemetry,'configure_default',lambda *a,**k:None)
    from eno_calibration.adapters.sdkpy import capture_worker as worker
    original=gc.isenabled()
    try:
        (gc.enable if initially_enabled else gc.disable)()
        cameras=Mock();cameras.__enter__=Mock(return_value=cameras);cameras.__exit__=Mock(return_value=False)
        monkeypatch.setattr(worker,'SdkCameraGroup',lambda *a:cameras)
        monkeypatch.setattr(worker,'VideoPreview',lambda cameras,*args,**kw:nullcontext(cameras))
        c=Capture(ROOT,'rear',tmp_path/'preview',tmp_path/'dataset')
        monkeypatch.setattr(c,'prepare_intrinsics',lambda:None)
        monkeypatch.setattr(c,'lock_camera_exposure',lambda *_:time.monotonic_ns())
        monkeypatch.setattr(c,'read_images',lambda *a:(
            {'cameras':{name:dict(accepted=True,exposure_monotonic_ns=time.monotonic_ns())
                        for name in c.config['camera_ids']}},{}))
        start=tmp_path/'start_capture.json'
        start.write_text(json.dumps(dict(after_monotonic_ns=time.monotonic_ns())))
        def fail_control_start(*a,**kw):
            assert not gc.isenabled()
            raise RuntimeError('injected startup failure')
        monkeypatch.setattr(worker,'MotionService',fail_control_start)
        with pytest.raises(RuntimeError,match='injected startup failure'):c.run(start)
        assert gc.isenabled()==initially_enabled
    finally:
        (gc.enable if original else gc.disable)()
