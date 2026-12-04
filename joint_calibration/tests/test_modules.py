import ast
import importlib
import json
from pathlib import Path
import subprocess
import sys
import time
from types import SimpleNamespace

import numpy as np
import pytest

from eno_calibration.application import create_session
from eno_calibration.contracts import CaptureSpec
from eno_calibration.export import config_for, write_configs
from eno_sdkpy.clock import JointSample, joints_at
from eno_sdkpy.cameras import CameraFrames
from eno_calibration.storage import write_json
from eno_calibration.workflow import Session

ROOT=Path(__file__).resolve().parents[1]


def test_core_imports_without_sdk_sim_or_web():
    code='import sys; from eno_calibration.workflow import Session; from eno_calibration.solver import Problem; assert not any(n.startswith(("mujoco","stark_sdk_py","eno_calibration.adapters")) for n in sys.modules)'
    subprocess.run([sys.executable,'-c',code],check=True)
    for path in (ROOT/'src/eno_calibration').glob('*.py'):
        if path.name=='application.py':continue
        tree=ast.parse(path.read_text())
        for node in ast.walk(tree):
            assert not (isinstance(node,ast.Call) and isinstance(node.func,ast.Name) and node.func.id in ('exec','eval'))


def test_plan_is_single_source_and_groups_are_separate(tmp_path):
    for group in ('front','rear'):
        s=create_session(ROOT,group,output=tmp_path/'config',sessions=tmp_path/group)
        assert s.spec.total==len(s.backend.plan)
        assert len(s.names)==4
        assert s.snapshot()['total']==s.spec.total
        assert not s.snapshot()['ready']
    front=json.loads((ROOT/'configs/front/hardware.json').read_text())
    rear=json.loads((ROOT/'configs/rear/hardware.json').read_text())
    front_chassis={physical for name,physical in front['camera_ids'].items()
                   if name.startswith('chassis') and physical}
    rear_chassis={physical for name,physical in rear['camera_ids'].items()
                  if name.startswith('chassis') and physical}
    assert front_chassis.isdisjoint(rear_chassis)


def test_four_fresh_views_required(tmp_path):
    session=create_session(ROOT,'front',output=tmp_path/'config',sessions=tmp_path/'sessions')
    session.clock=lambda:100
    session._set('preview')
    frame=dict(timestamp=100,placement_ready=True,cameras={n:dict(detected=True,in_guide=True) for n in session.names})
    for change in ('none','stale','missing','outside','unstable'):
        bad=json.loads(json.dumps(frame))
        if change=='none':bad={}
        if change=='stale':bad['timestamp']=90
        if change=='missing':bad['cameras'].pop(session.names[0])
        if change=='outside':bad['cameras'][session.names[0]]['in_guide']=False
        if change=='unstable':bad['placement_ready']=False
        session.preview_store.clear();session._last_frame={}
        session.preview_store.update('frame',bad)
        with pytest.raises(ValueError):session.request_start()
    session.preview_store.update('frame',frame)
    session.request_start()
    with pytest.raises(ValueError):session.request_start()
    session.cancel()
    with pytest.raises(ValueError):session.request_start()
    assert not session.output.exists()


def test_camera_bundles_preserve_skew_freshness_and_no_repeat():
    names=['a','b','c','d'];q=CameraFrames(names)
    now=time.monotonic();stamp=time.time_ns()//1000
    for i,name in enumerate(names):
        q.put(name,SimpleNamespace(stream_id=name,timestamp_us=stamp+i*100))
    assert q.bundle(max_skew_us=50,max_age_s=1,now=now+.1,realtime_us=stamp+1000) is None
    result=q.bundle(max_skew_us=1000,max_age_s=1,now=now+.1,realtime_us=stamp+1000)
    assert set(result)==set(names)
    assert q.bundle(max_skew_us=1000,max_age_s=1) is None
    for name in names:q.put(name,SimpleNamespace(stream_id=name,timestamp_us=stamp+2000))
    assert q.bundle(max_skew_us=1000,max_age_s=.5,now=now+2,realtime_us=stamp+2000000) is None


def test_joint_clock_needs_verified_bracket():
    a=JointSample(1000,(0.,0.,0.,0.),'CLOCK_REALTIME',True)
    b=JointSample(2000,(1.,2.,3.,4.),'CLOCK_REALTIME',True)
    np.testing.assert_array_equal(joints_at(1500,a,b,max_gap_us=1500),[.5,1,1.5,2])
    for invalid in (JointSample(1000,a.positions,'tick',True),JointSample(1000,a.positions,a.clock,False)):
        with pytest.raises(ValueError):joints_at(1500,invalid,b,max_gap_us=1500)
    with pytest.raises(ValueError):joints_at(2500,a,b,max_gap_us=1500)
    with pytest.raises(ValueError):joints_at(1500,a,b,max_gap_us=500)


class FakeJob:
    def __init__(self,code=None):self.code=code;self.stopped=False
    def poll(self):return self.code
    def stop(self):self.stopped=True;self.code=0


class FakeBackend:
    spec=CaptureSpec('front',('chassis_front_left','chassis_front_right','head_front_left','head_front_right'),3,True)
    def __init__(self,fail=False):self.preview_job=FakeJob();self.capture_job=FakeJob();self.fail=fail
    def preview(self,directory,publish):
        if self.fail:raise RuntimeError('initialization failed')
        return self.preview_job
    def capture(self,directory,publish):
        dataset=directory/'dataset';dataset.mkdir()
        write_json(dataset/'observations.json',dict(complete=False,frames=[]))
        return self.capture_job,dataset


class ForbiddenSolver:
    def start(self,*args):raise AssertionError('Incomplete/cancelled capture must never fit')


def await_state(s,state):
    end=time.monotonic()+3
    while s.state!=state and time.monotonic()<end:time.sleep(.01)
    assert s.state==state


def test_cancel_reclaims_capture_and_preserves_old_config(tmp_path):
    backend=FakeBackend();out=tmp_path/'config';out.mkdir();(out/'front_calibration.json').write_text('previous')
    s=Session(backend,ForbiddenSolver(),dict(freshness_seconds=5),root=tmp_path/'sessions',output=out)
    s.start_preview();await_state(s,'preview')
    s.preview_store.update('frame',dict(timestamp=time.monotonic(),placement_ready=True,cameras={n:dict(detected=True,in_guide=True) for n in s.names}))
    s.request_start()
    end=time.monotonic()+3
    while not (s.directory/'dataset').exists() and time.monotonic()<end:time.sleep(.01)
    s.close()
    assert s.state=='cancelled' and backend.preview_job.stopped and backend.capture_job.stopped
    assert (out/'front_calibration.json').read_text()=='previous'
    assert not (s.directory/'config').exists()


@pytest.mark.parametrize('cancel_during_handoff',[False,True])
def test_session_preserves_preview_job_through_capture_handoff(tmp_path,cancel_during_handoff):
    from threading import Event

    retiring=Event();release=Event()
    started=[]
    class RetainedJob(FakeJob):
        def retire_manual(self):
            retiring.set()
            assert release.wait(3)
        def start_capture(self):
            started.append(self)
            self.code=1
            return tmp_path/'dataset'

    backend=FakeBackend()
    job=backend.preview_job=RetainedJob()
    backend.capture=lambda *_:pytest.fail('Preview camera job must be retained')
    session=Session(backend,ForbiddenSolver(),dict(freshness_seconds=5),
                    root=tmp_path/'sessions',output=tmp_path/'out')
    session.start_preview();await_state(session,'preview')
    session.preview_store.update('frame',dict(timestamp=time.monotonic(),placement_ready=True,
        cameras={n:dict(detected=True,in_guide=True) for n in session.names}))
    try:
        session.request_start()
        assert retiring.wait(3)
        assert session.process is job and not job.stopped
        if cancel_during_handoff:
            session.cancel()
    finally:
        release.set()
        session.thread.join(3)
        session.close()
    assert not session.thread.is_alive()
    assert started==([] if cancel_during_handoff else [job])
    assert job.stopped
    assert session.state==('cancelled' if cancel_during_handoff else 'error')
    assert session.frame()['placement_ready']


def test_backend_failure_and_preview_cancel(tmp_path):
    s=Session(FakeBackend(True),ForbiddenSolver(),dict(freshness_seconds=5),root=tmp_path/'a',output=tmp_path/'out')
    s.start_preview();await_state(s,'error');s.close()
    assert 'initialization failed' in s.error
    backend=FakeBackend()
    s=Session(backend,ForbiddenSolver(),dict(freshness_seconds=5),root=tmp_path/'b',output=tmp_path/'out')
    s.start_preview();await_state(s,'preview');s.close()
    assert s.state=='cancelled' and backend.preview_job.stopped


def test_capture_error_preserves_cause_and_shutdown_status(tmp_path):
    from unittest.mock import Mock

    backend=FakeBackend()
    session=Session(backend,ForbiddenSolver(),dict(freshness_seconds=5),
                    root=tmp_path/'sessions',output=tmp_path/'out')
    session.start_preview()
    await_state(session,'preview')
    session.preview_store.update('frame',dict(timestamp=time.monotonic(),placement_ready=True,
        cameras={n:dict(detected=True,in_guide=True) for n in session.names}))
    session.request_start()
    dataset=session.directory/'dataset'
    end=time.monotonic()+3
    while session.process is not backend.capture_job and time.monotonic()<end:
        time.sleep(.01)
    assert session.process is backend.capture_job
    write_json(dataset/'error.json',dict(error='Chassis odometry stale >50ms'))
    backend.capture_job.stop=Mock(side_effect=[RuntimeError('未收到 SDK 停止/关闭回执'),None])
    backend.capture_job.code=1
    session.thread.join(timeout=3)
    assert not session.thread.is_alive()
    status=session.snapshot()
    assert status['state']=='error'
    assert 'Chassis odometry stale >50ms' in status['error']
    assert '未收到 SDK 停止/关闭回执' in status['error']
    session._stop_process()
    session.close()


def test_pattern_orientation():
    from eno_calibration.checkerboard import check_pixel_convention
    assert len(check_pixel_convention())==4


def test_json_object_order_cannot_change_optimizer_camera_order():
    from eno_calibration.geometry import camera_order, parent_poses
    for group in ('front','rear'):
        nominal=json.loads((ROOT/'configs'/group/'nominal.json').read_text())
        expected=nominal['camera_order']
        nominal.pop('camera_order')
        nominal['camera_parents']=dict(reversed(list(nominal['camera_parents'].items())))
        assert camera_order(nominal)==expected
        parents=parent_poses(np.zeros(4),nominal)
        np.testing.assert_array_equal(parents[0,:2],np.tile(np.eye(4),(2,1,1)))


@pytest.mark.parametrize('decision',['save','discard','reject'])
def test_complete_workflow_reviews_fit_before_export(tmp_path,decision):
    import shutil
    class CompleteBackend(FakeBackend):
        def capture(self,directory,publish):
            dataset=directory/'dataset';dataset.mkdir()
            shutil.copy2(ROOT/'configs/front/nominal.json',dataset/'nominal.json')
            write_json(dataset/'observations.json',dict(complete=True,frames=[{'id':i} for i in range(self.spec.total)]))
            return FakeJob(0),dataset
    fit_error = 999. if decision == 'reject' else .2
    class ResultSolver:
        def start(self,dataset,output,log):
            nominal=json.loads((dataset/'nominal.json').read_text())
            write_json(output/'calibration.json',dict(success=True,jacobian_rank=1,parameter_count=1,
                active_bound_indices=[],joint_offsets_rad=[0,0,0,0],camera_transforms=nominal['cameras'],
                train=metrics(nominal,.1),validation=metrics(nominal,fit_error)))
            return FakeJob(0)
    out=tmp_path/'config';out.mkdir();(out/'rear_calibration.json').write_text('untouched')
    s=Session(CompleteBackend(),ResultSolver(),dict(freshness_seconds=5),root=tmp_path/'sessions',output=out)
    s.start_preview();await_state(s,'preview')
    s.preview_store.update('frame',dict(timestamp=time.monotonic(),placement_ready=True,cameras={n:dict(detected=True,in_guide=True) for n in s.names}))
    (out/'front_calibration.json').write_text('previous accepted config')
    try:
        s.request_start()
        await_state(s,'review')
        result=s.snapshot()['result']
        assert result['reprojection']['validation']['all_px']==fit_error
        assert len(result['reprojection']['validation']['per_camera_px'])==4
        assert result['stereo_baselines_mm']==pytest.approx(dict(chassis=60.,head=60.))
        assert (out/'front_calibration.json').read_text()=='previous accepted config'
        assert not (s.directory/'config').exists()
        with pytest.raises(ValueError,match='保存'):
            s.configuration()
        if decision == 'save':
            assert result['can_save']
            s.save_result()
            s.save_result()
            assert s.state=='complete'
            name,data=s.configuration()
            assert data==(out/name).read_bytes()
        else:
            if decision == 'reject':
                assert not result['can_save']
                with pytest.raises(ValueError,match='quality'):
                    s.save_result()
            s.discard_result()
            assert s.state=='discarded'
            assert (out/'front_calibration.json').read_text()=='previous accepted config'
            assert (s.directory/'fit/calibration.json').exists()
    finally:
        s.close()
    assert (out/'rear_calibration.json').read_text()=='untouched'
    assert s.snapshot()['total']==3


def test_web_bind_failure_closes_session(tmp_path,monkeypatch):
    from eno_calibration.adapters.web import server
    backend=FakeBackend()
    s=Session(backend,ForbiddenSolver(),dict(freshness_seconds=5),root=tmp_path/'sessions',output=tmp_path/'out')
    def failure(*args):raise OSError('address in use')
    monkeypatch.setattr(server,'ThreadingHTTPServer',failure)
    with pytest.raises(OSError):server.serve(s,dict(port=8091),host='127.0.0.1')
    assert s.state=='error' and s.thread is None
    assert not s.output.exists()


@pytest.mark.parametrize('state',['error','cancelled','complete'])
def test_terminal_video_returns_selected_cached_jpeg(tmp_path,state):
    from http.server import ThreadingHTTPServer
    from threading import Event,Thread
    from urllib.error import HTTPError
    from urllib.request import urlopen
    from eno_calibration.adapters.web.server import handler

    session=Session(FakeBackend(),ForbiddenSolver(),dict(freshness_seconds=5),
                    root=tmp_path/'sessions',output=tmp_path/'out')
    frames={session.names[0]:b'left JPEG',session.names[1]:b'right JPEG'}
    session.preview_store.update('video',{},frames)
    session._set(state)
    closing=Event()
    with ThreadingHTTPServer(('127.0.0.1',0),handler(session,'fixture',closing)) as server:
        thread=Thread(target=server.serve_forever,kwargs={'poll_interval':.05})
        thread.start()
        try:
            endpoint=f'http://127.0.0.1:{server.server_port}/video.mjpg?camera='
            for name,frame in frames.items():
                with urlopen(endpoint+name,timeout=2.) as response:
                    assert response.headers.get_content_type()=='image/jpeg'
                    assert response.read()==frame
            with pytest.raises(HTTPError) as error:
                urlopen(endpoint+session.names[2],timeout=2.)
            assert error.value.code==404
        finally:
            closing.set()
            server.shutdown()
            thread.join()
            session.close()


def test_web_reuses_existing_network_module():
    from eno_calibration.adapters.web.server import default_ipv4
    from eno_web.network import default_ipv4 as original
    assert default_ipv4 is original


def metrics(nominal, error):
    return dict(rms_px=error, corners=40, minimum_depth_m=1.,
                per_camera={name:dict(rms_px=error,corners=10) for name in nominal['cameras']})
