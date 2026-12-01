import json
import numpy as np
import pytest
from eno_calibration.adapters.sdkpy.motion import JointTrajectory, source_config, sdk_root, MotionService
from eno_calibration.adapters.sdkpy.parking import WheelParking
from stark_sdk_py.control.mobile_base_control.mobile_base_post_processor import MobileBasePostProcessConfig


def parking():
    config=json.loads(source_config().read_text())['controllers']['mobile_base']
    return WheelParking(MobileBasePostProcessConfig.from_controller_config(config),sdk_root()/config['urdf_path'],JointTrajectory)


def test_radial_angles_and_complete_park_release_cycle():
    p=parking();initial=np.array([2.4,-2.4,-2.4,2.4])
    targets=p.targets(initial)
    np.testing.assert_allclose(np.sin(targets-p.radial),0,atol=1e-14)
    assert np.all(targets>=p.lower) and np.all(targets<=p.upper)
    p.requested=True;q,v=p.update(10.,initial)
    np.testing.assert_allclose(q,initial)
    for t in np.linspace(0,p.curve.duration,100):
        q,v=p.update(10.+t,initial)
        assert np.all(q>=p.lower) and np.all(q<=p.upper)
        assert max(abs(v))<=.15+1e-12
    assert p.phase=='parked'
    np.testing.assert_allclose(q,targets)
    p.requested=False;p.update(100.,targets)
    assert p.phase=='releasing'
    assert p.update(101.+p.curve.duration,initial) is None
    assert p.phase=='driving' and p.reset_pending
    np.testing.assert_allclose(p.target,initial)


def test_invalid_measured_steering_rejected():
    p=parking()
    for value in ([0]*3,[np.nan]*4,[3.0]*4):
        with pytest.raises(ValueError):p.targets(value)


def test_driving_while_parked_rejected(tmp_path):
    m=MotionService(tmp_path,{},[]);m.check=lambda:dict(pose=[0]*3)
    m.parking=parking();m.parking.requested=True
    with pytest.raises(RuntimeError,match='Release'):m.move_base([1,0,0])
    assert m.base_target is None
    m.parking.requested=False;m.parking.phase='releasing'
    with pytest.raises(RuntimeError,match='Release'):m.move_base([1,0,0])
    m.parking.phase='driving';m.move_base([1,0,0])
    np.testing.assert_array_equal(m.base_target,[1,0,0])


def test_steering_motion_blocks_stationarity(tmp_path):
    import time
    m=MotionService(tmp_path,{},[],simulation=True);now=time.monotonic_ns()
    for i in range(120):
        m.history.append(dict(host_ns=now-(119-i)*10_000_000,position=[0.]*4,velocity=[0.]*4,
            pose=[0.]*3,twist=[0.]*3,steer_position=[0.]*4,steer_velocity=[0.]*4,
            wheel_velocity=[0.]*4,parking_phase='parked',requested_steer=[0.]*4))
    assert m.wheels_parked()
    m.history[-1]['steer_position'][0]=.02
    assert not m.wheels_parked()
    m.history[-1]['steer_position'][0]=0
    m.history[-1]['parking_phase']='parking'
    assert m.stationary() is None


def test_stationary_wrong_parking_angle_does_not_pass(tmp_path):
    import time
    m=MotionService(tmp_path,{},[],simulation=True);now=time.monotonic_ns()
    for i in range(120):
        m.history.append(dict(host_ns=now-(119-i)*10_000_000,position=[0.]*4,velocity=[0.]*4,
            pose=[0.]*3,twist=[0.]*3,steer_position=[.02]*4,steer_velocity=[0.]*4,
            wheel_velocity=[0.]*4,parking_phase='parked',requested_steer=[0.]*4))
    assert m.stationary() is None


def test_parking_speed_cap_independent_of_waist(tmp_path):
    m=MotionService(tmp_path,{},[])
    start=np.zeros(4);target=np.full(4,np.pi/2);limits=np.full(4,2.)
    park=m.make_parking_trajectory(start,target,limits)
    waist=m.make_trajectory(start,target,limits)
    assert park.duration<waist.duration
    assert park.duration==pytest.approx(max(2.,1.875*(np.pi/2),np.sqrt(5.774*(np.pi/2)/.6)))
    np.testing.assert_allclose(park.at(0)[1:],np.zeros((2,4)),atol=1e-12)
    np.testing.assert_allclose(park.at(park.duration)[1:],np.zeros((2,4)),atol=1e-12)
    for t in np.linspace(0,park.duration,101):
        q,v,a=park.at(t)
        assert np.max(abs(v))<=1.+1e-9
        assert np.max(abs(a))<=.6+1e-9
    limited=m.make_parking_trajectory(start,target,np.full(4,.1))
    assert max(abs(limited.at(limited.duration/2)[1]))<=.1+1e-9
    assert max(abs(waist.at(waist.duration/2)[1]))<=.15+1e-9


def test_standstill_tolerates_velocity_noise_but_rejects_drift(tmp_path):
    import time
    m=MotionService(tmp_path,{},[]);now=time.monotonic_ns()
    for i in range(120):
        m.history.append(dict(host_ns=now-(119-i)*10_000_000,position=[0.]*4,velocity=[0.]*4,
            pose=[0.]*3,twist=[.003,0.,.004],steer_position=[0.]*4,steer_velocity=[.009]*4,
            wheel_velocity=[0.]*4,parking_phase='parked',requested_steer=[0.]*4))
    assert m.stationary() is not None
    for axis in (0,2):
        m.history[-1]['twist'][axis]=.006
        assert m.stationary() is None
        m.history[-1]['twist'][axis]=.003 if axis==0 else .004
    m.history[-1]['pose'][0]=.002
    assert m.stationary() is None
    m.history[-1]['pose'][0]=0.
    m.history[-1]['parking_phase']='parking'
    assert m.stationary() is None
