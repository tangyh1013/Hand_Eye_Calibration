"""Actual shared task ABI with an ideal plant; does not open robot hardware."""
import json
import numpy as np
from eno_calibration.adapters.sdkpy.move_to_pose import MoveToPose
from eno_calibration.adapters.sdkpy.motion import MotionService,source_config
from stark_sdk_py.control.mobile_base_control.mobile_base_post_processor import MobileBasePostProcessConfig
import pytest


def test_calibration_has_explicit_task_backend(tmp_path,monkeypatch):
    monkeypatch.setenv('ENO_CALIBRATION_STATION_CONTROLLER','legacy')
    m=MotionService(tmp_path,{},[])
    assert m.station_controller=='move_to_pose'
    m.check=lambda:dict(move_arrived=False,move_target=[0,0,0],pose=[0,0,0])
    assert not m.base_arrived([0,0,0])  # Geometric coincidence alone is not completion.
    m.check=lambda:dict(move_arrived=True,move_target=[1,0,0])
    assert not m.base_arrived([0,0,0])
    assert m.base_arrived([1,0,0])


@pytest.mark.parametrize('arrival_tolerance', [None, (.004, np.deg2rad(.4))])
def test_shared_task_arrival_cancel_drain_and_restart(tmp_path, arrival_tolerance):
    cfg=MobileBasePostProcessConfig.from_controller_config(json.loads(source_config().read_text())['controllers']['mobile_base'])
    move=MoveToPose(tmp_path,cfg,arrival_tolerance=arrival_tolerance);p=np.zeros(3);v=np.zeros(3);now=1.
    if arrival_tolerance is not None:
        effective = move.runtime.configuration['move_to_pose']
        assert (effective['position_tolerance'], effective['yaw_tolerance']) == arrival_tolerance
    try:
        for target in ([.15,.08,.1],[-.1,.05,-.1]):
            for i in range(10000):
                frame=move.step(p,v,np.zeros(8),np.zeros(4),target,now,.01);now+=.01
                assert np.isfinite(frame.steer_positions).all()
                c,s=np.cos(p[2]),np.sin(p[2]);cmd=move.command
                v=np.array([c*cmd[0]-s*cmd[1],s*cmd[0]+c*cmd[1],cmd[2]])
                p+=v*.01
                if move.arrived:break
            else:raise AssertionError(move.status)
            limit_m, limit_yaw = arrival_tolerance or (.005, np.deg2rad(.5))
            assert np.linalg.norm(p[:2]-np.asarray(target)[:2]) < limit_m
            assert abs(p[2]-target[2]) < limit_yaw
            for i in range(100):
                move.step(p,np.zeros(3),np.zeros(8),np.zeros(4),None,now,.01);now+=.01
                if move.idle:break
            assert move.idle and not move.arrived
            np.testing.assert_array_equal(move.command,np.zeros(3))
    finally:move.close()
    assert move.driver is None and move.runtime is None
    cfg=json.loads((tmp_path/'station_controller.json').read_text())
    assert cfg['implementation']=='move_to_pose' and not cfg['collision_aware']
    assert len(json.loads((tmp_path/'move_reports.json').read_text()))>=2
