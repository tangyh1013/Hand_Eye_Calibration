import json
import math
import threading
import time
from pathlib import Path
from unittest.mock import Mock
import pytest
from eno_calibration.adapters.sdkpy.manual_preview import ManualPreview
from eno_calibration.jobs import ProcessJob
from eno_calibration.workflow import Session
from eno_web.panel import Panel


def preview(tmp_path):
    obj=object.__new__(ManualPreview)
    obj.directory=tmp_path;obj.retiring=False;obj.manual=Mock();obj.manual.poll.return_value=None
    obj.dataset=tmp_path/'dataset';obj.start_file=tmp_path/'start_capture.json'
    obj.capture_requested=False
    obj.panel=Panel.__new__(Panel)
    p=obj.panel;p.output=tmp_path;p.allowed={'manual','stop'};p.lock=threading.Lock()
    p.limits={'max_speed_m_s':.15,'max_yaw_rate_rad_s':.3}
    p.clients={};p.owner=None;p.owner_until=0.;p.last_command=None
    (tmp_path/'manual').mkdir()
    (tmp_path/'manual/status.json').write_text(json.dumps({'updated':time.monotonic()}))
    return obj


def message(sequence=1,client='a',keys=None,deadline=None):
    return dict(client=client,sequence=sequence,kind='manual',keys=keys or ['w','q','a'],
                forward=100,lateral=100,yaw=100,deadline=deadline or time.monotonic()+.3)


def test_manual_combined_axes_limits_expiry_sequence_and_stop(tmp_path):
    job=preview(tmp_path)
    command=job.manual_command(message())['command']
    assert 0<command['vx'] and 0<command['vy'] and command['wz']==.3
    assert math.hypot(command['vx'],command['vy'])==pytest.approx(.15)
    assert job.manual_command(message())=={'ignored':True}
    with pytest.raises(ValueError,match='Another browser'):job.manual_command(message(client='b'))
    with pytest.raises(ValueError,match='Expired'):job.manual_command(message(2,deadline=time.monotonic()-1))
    job.manual_command(dict(client='b',sequence=2,kind='stop'))
    assert json.loads((tmp_path/'command.json').read_text())['kind']=='stop'
    job.retiring=True
    with pytest.raises(ValueError,match='退出'):job.manual_command(message(3))


def test_handoff_waits_for_owner_and_refuses_unconfirmed_stop(tmp_path,monkeypatch):
    job=preview(tmp_path);order=[]
    job.panel.close=lambda:order.append('zero')
    job.manual.stop=lambda:order.append('sdk_closed')
    monkeypatch.setattr(ProcessJob,'stop',lambda s:order.append('camera_closed'))
    monkeypatch.setattr(job,'poll',lambda:None)
    job.retire_manual()
    assert order==['zero','sdk_closed']
    assert job.start_capture()==job.dataset
    assert json.loads(job.start_file.read_text())['after_monotonic_ns']<=time.monotonic_ns()
    assert 'camera_closed' not in order


def test_missing_manual_receipt_never_starts_capture_and_camera_can_close(tmp_path,monkeypatch):
    job=preview(tmp_path)
    job.manual.stop=Mock(side_effect=RuntimeError('no receipt'))
    closed=[]
    monkeypatch.setattr(ProcessJob,'stop',lambda s:closed.append(s))
    with pytest.raises(RuntimeError,match='receipt'):
        job.retire_manual()
    with pytest.raises(RuntimeError,match='遥控'):
        job.start_capture()
    assert not job.start_file.exists()
    with pytest.raises(RuntimeError,match='receipt'):
        job.stop()
    assert closed==[job]


def test_session_rejects_manual_after_start_or_cancel():
    session=Session.__new__(Session);session.lock=threading.RLock();session.process=Mock()
    for state in ('starting','capturing','fitting','cancelling','complete','error'):
        session.state=state
        with pytest.raises(ValueError):session.manual_command(message())
    session.state='preview';session.manual_command();session.process.enable_manual.assert_called_once()


def test_manual_start_is_lazy_and_idempotent(tmp_path,monkeypatch):
    from eno_calibration.adapters.sdkpy import backend
    fake=Mock();monkeypatch.setattr(backend,'HardwareJob',fake)
    monkeypatch.setattr('eno_calibration.adapters.sdkpy.manual_preview.source_config',lambda:Path('/cfg'))
    job=ManualPreview.__new__(ManualPreview);job.directory=tmp_path;job.manual=None;job.retiring=False
    job.enable_manual();job.enable_manual();fake.assert_called_once()
    assert '--no-panel' in fake.call_args[0][0]
