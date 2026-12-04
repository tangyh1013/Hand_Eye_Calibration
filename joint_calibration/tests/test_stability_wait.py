"""Transient readiness is retriable; cancellation and real faults still propagate."""
from types import SimpleNamespace
import pytest
from eno_calibration.adapters.sdkpy.motion import MotionService


def test_release_checks_once_and_commits_under_same_lock(tmp_path):
    m=MotionService(tmp_path,{},[]);m.parking=SimpleNamespace(requested=True)
    answers=iter([False,False,True])
    def ready():
        assert m.lock._is_owned()
        return next(answers)
    m.wheels_parked=ready
    assert m.release_wheels() is False and m.parking.requested
    assert m.release_wheels() is False and m.parking.requested
    assert m.release_wheels() is True and not m.parking.requested
    def fault():raise TimeoutError('stale feedback')
    m.wheels_parked=fault
    with pytest.raises(TimeoutError,match='stale'):m.release_wheels()


def test_park_and_native_start_wait_without_changing_request(tmp_path):
    m=MotionService(tmp_path,{},[]);m.parking=SimpleNamespace(requested=False,phase='driving')
    m.stationary=lambda:None;m.check=lambda:{'pose':[0,0,0]}
    assert m.park_wheels() is False and not m.parking.requested
    m.native_move=object()
    assert m.move_base([1,0,0]) is False and m.base_target is None
    m.stationary=lambda:(1,2)
    assert m.move_base([1,0,0]) is True
    with pytest.raises(RuntimeError,match='Clear base target'):m.park_wheels()
    m.base_target=None
    assert m.park_wheels() is False  # Native task still owns its stopping phase.
    m.check=lambda:{'pose':[0,0,0],'move_idle':True}
    assert m.park_wheels() is True and m.parking.requested


@pytest.mark.parametrize('kind',['simulation','hardware'])
def test_wait_can_exceed_old_deadline_and_remains_cancellable(monkeypatch,kind):
    if kind=='simulation':
        from eno_calibration.adapters.simulation import physics_worker as module
        c=module.PhysicalCapture.__new__(module.PhysicalCapture)
        c.motion=None;c.progress=lambda *a:None;c.images=lambda:None
        invoke=lambda pred,timeout:c.wait(pred,{},'等待停稳',timeout)
    else:
        from eno_calibration.adapters.sdkpy import capture_worker as module
        c=module.Capture.__new__(module.Capture)
        c.read_images=lambda *_:pytest.fail('Wait must leave image processing to the video stream')
        invoke=lambda pred,timeout:c.wait(None,None,pred,'等待停稳',timeout)
    clock=[0.]
    monkeypatch.setattr(module,'time',SimpleNamespace(monotonic=lambda:clock[0],sleep=lambda _:clock.__setitem__(0,clock[0]+60.)))
    checks=[];c.check=lambda *a:checks.append(clock[0])
    answers=iter([False,False,True]);invoke(lambda:next(answers),None)
    assert checks==[0.,60.,120.]
    with pytest.raises(TimeoutError):invoke(lambda:False,40)
    def cancel(*a):raise InterruptedError('cancelled')
    c.check=cancel
    with pytest.raises(InterruptedError):invoke(lambda:False,None)
    def fault(*a):raise RuntimeError('SDK control failed')
    c.check=fault
    with pytest.raises(RuntimeError,match='SDK'):invoke(lambda:False,None)
