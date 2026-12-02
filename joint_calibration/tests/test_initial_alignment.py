"""Known geometry and task sequencing; no DDS or physical motion."""
import json
from pathlib import Path
import cv2
import numpy as np
import pytest
from eno_calibration.checkerboard import object_points
from eno_calibration.initial_alignment import InitialAlignment,AlignmentPorts,planar_transform,pose_difference

ROOT=Path(__file__).resolve().parents[1]


def scene(group='rear',global_yaw=0.,offset=(.15,.1,.08),mount_offset=(0.,0.,0.),pixel_noise=.003):
    nominal=json.loads((ROOT/'configs'/group/'nominal.json').read_text())
    station=json.loads((ROOT/'configs'/group/'plan.json').read_text())[0]['station']
    config=json.loads((ROOT/'configs'/group/'hardware.json').read_text())['initial_alignment']
    config=dict(config,nominal_base_from_chassis_xyyaw=list(mount_offset))
    K=np.array([[816.,0,815.5],[0,816.,631.5],[0,0,1.]])
    world=planar_transform([3.,-4.,global_yaw])
    B=np.array([[0,0,-1,2.2],[-1,0,0,.1],[0,1,0,.3],[0,0,0,1.]])
    B=world@B
    yaw=np.deg2rad(station['yaw_offset_deg'])+(np.pi if group=='rear' else 0)
    C=world@planar_transform([2.2-station['distance_axis_m'],.1+station['lateral_m'],yaw])
    desired=C@np.linalg.inv(planar_transform(mount_offset))
    goal=np.r_[desired[:2,3],np.arctan2(desired[1,0],desired[0,0])]
    pose=goal+offset
    def record(pose):
        chassis=planar_transform(pose)@planar_transform(mount_offset)
        chassis[2,3]=.1354231
        result=dict(cameras={})
        for name in ('chassis_front_left','chassis_front_right') if group=='front' else ('chassis_left','chassis_right'):
            camera_from_board=np.linalg.inv(chassis@np.array(nominal['cameras'][name]))@B
            T=camera_from_board
            pixels=cv2.projectPoints(object_points(),cv2.Rodrigues(T[:3,:3])[0],T[:3,3],K,None)[0].reshape(-1,2)
            # Exact half-turn, noise-free IPPE is numerically degenerate in OpenCV.
            # Fixed subpixel observation noise models real corner measurements.
            pixels+=np.random.default_rng(7).normal(0,pixel_noise,pixels.shape)
            result['cameras'][name]=dict(accepted=True,object_points=object_points().tolist(),pixels=pixels.tolist())
        return result
    return nominal,K,station,config,goal,pose,record


@pytest.mark.parametrize('group',['front','rear'])
@pytest.mark.parametrize('yaw',[0.,.8,-2.4])
@pytest.mark.parametrize('mount',[(0.,0.,0.),(.07,-.02,.1)])
def test_first_station_from_board_is_invariant_to_odom_frame(group,yaw,mount):
    nom,K,station,cfg,goal,pose,record=scene(group,yaw,mount_offset=mount)
    alignment=InitialAlignment(nom,K,group,station,cfg)
    target,quality=alignment.estimate(record(pose),pose)
    error=pose_difference(target,goal)
    assert error[0]<.001 and error[1]<.001
    assert quality['pair_translation_m']<.001


def test_task_moves_then_requires_fresh_stationary_confirmation():
    nom,K,station,cfg,goal,pose,record=scene()
    now=[0.];observed=[pose];moves=[];samples=[]
    alignment=InitialAlignment(nom,K,'rear',station,cfg,clock=lambda:now[0])
    def observe(timeout):
        now[0]+=.1;samples.append(observed[0].copy())
        return record(observed[0]),observed[0].copy()
    def move(target,timeout):moves.append(target.copy());observed[0]=target.copy()
    result=alignment.run(AlignmentPorts(observe,move,lambda _:None))
    assert result['aligned'] and len(moves)==1
    assert len(samples)==2*cfg['stable_frames']
    assert pose_difference(moves[0],goal)[0]<.001
    assert result['reference']=='nominal_mounts_not_calibration_truth'


def test_already_at_start_does_not_issue_motion():
    nom,K,station,cfg,goal,_,record=scene(offset=(0,0,0))
    alignment=InitialAlignment(nom,K,'rear',station,cfg)
    result=alignment.run(AlignmentPorts(lambda _: (record(goal),goal),lambda *_:pytest.fail('Unexpected move'),lambda _:None))
    assert result['aligned'] and result['moves']==[]


def test_missing_board_times_out_without_motion():
    nom,K,station,cfg,_,pose,record=scene();cfg=dict(cfg,timeout_s=2.)
    now=[0.];alignment=InitialAlignment(nom,K,'rear',station,cfg,clock=lambda:now[0])
    bad=record(pose);bad['cameras']['chassis_left']['accepted']=False
    def observe(_):now[0]+=.2;return bad,pose
    with pytest.raises(TimeoutError,match='未检测到'):
        alignment.run(AlignmentPorts(observe,lambda *_:pytest.fail('Unexpected move'),lambda _:None))


def test_rejected_stereo_reports_both_cameras_and_never_moves(monkeypatch):
    from eno_localization.sources import planar_board

    nom,K,station,cfg,_,pose,record=scene('front')
    cfg=dict(cfg,timeout_s=1.)
    now=[0.]
    alignment=InitialAlignment(nom,K,'front',station,cfg,clock=lambda:now[0])
    monkeypatch.setattr(planar_board,'pose_candidates',lambda *_:[])
    def observe(_):
        now[0]+=.2
        return record(pose),pose
    with pytest.raises(TimeoutError,match='chassis_front_left.*chassis_front_right'):
        alignment.run(AlignmentPorts(observe,lambda *_:pytest.fail('Unexpected move'),lambda _:None))
    assert alignment.diagnostics['rejected_observations']==4
    assert alignment.diagnostics['moves']==[]
    assert 'chassis_front_left' in alignment.diagnostics['last_rejection']
    assert 'chassis_front_right' in alignment.diagnostics['last_rejection']


def test_front_smoke_threshold_only_relaxes_reprojection(monkeypatch):
    from eno_localization.sources import planar_board

    nom,K,station,cfg,goal,pose,record=scene('front')
    configured=InitialAlignment(nom,K,'front',station,cfg)
    assert configured.max_reprojection_error_px==10.0
    views=record(pose)
    candidates=planar_board.pose_candidates
    def with_error(sample,matrix):
        return [(2.3,candidates(sample,matrix)[0][1])]
    monkeypatch.setattr(planar_board,'pose_candidates',with_error)
    target,quality=configured.estimate(views,pose)
    assert quality['max_reprojection_error_px']==10.0
    assert all(error<.001 for error in pose_difference(target,goal))
    cfg.pop('max_reprojection_error_px')
    strict=InitialAlignment(nom,K,'front',station,cfg)
    with pytest.raises(planar_board.PlanarBoardPoseRejected,match='rejected'):
        strict.estimate(views,pose)

    other=record(pose+[.2,0,0])
    views['cameras']['chassis_front_right']=other['cameras']['chassis_front_right']
    with pytest.raises(planar_board.PlanarBoardPoseRejected,match='不一致'):
        configured.estimate(views,pose)

    def ambiguous(sample,matrix):
        transform=candidates(sample,matrix)[0][1]
        return [(2.3,transform),(2.32,transform)]
    monkeypatch.setattr(planar_board,'pose_candidates',ambiguous)
    with pytest.raises(planar_board.PlanarBoardPoseRejected,match='ambiguous'):
        configured.estimate(record(pose),pose)


def test_disagreeing_stereo_does_not_authorize_motion():
    from eno_localization.sources.planar_board import PlanarBoardPoseRejected
    nom,K,station,cfg,_,pose,record=scene()
    bad=record(pose);shifted=record(pose+[.2,0,0]);bad['cameras']['chassis_right']=shifted['cameras']['chassis_right']
    with pytest.raises(PlanarBoardPoseRejected,match='不一致'):
        InitialAlignment(nom,K,'rear',station,cfg).estimate(bad,pose)


def test_unsuccessful_motion_is_bounded_and_never_accepts_old_goal():
    nom,K,station,cfg,_,pose,record=scene();moves=[]
    alignment=InitialAlignment(nom,K,'rear',station,cfg)
    with pytest.raises(RuntimeError,match='未开始正式采样'):
        alignment.run(AlignmentPorts(lambda _:(record(pose),pose),lambda *args:moves.append(args[0]),lambda _:None))
    assert len(moves)==cfg['max_moves']


def test_cancel_from_observation_propagates_without_motion():
    nom,K,station,cfg,_,_,_=scene()
    def cancel(_):raise InterruptedError('user cancelled')
    with pytest.raises(InterruptedError):
        InitialAlignment(nom,K,'rear',station,cfg).run(AlignmentPorts(cancel,lambda *_:pytest.fail('Unexpected move'),lambda _:None))


def test_noiseless_ippe_never_accepts_a_wrong_solution():
    from eno_localization.sources.planar_board import PlanarBoardPoseRejected
    nom,K,station,cfg,goal,pose,record=scene(pixel_noise=0.)
    try:target,_=InitialAlignment(nom,K,'rear',station,cfg).estimate(record(pose),pose)
    except PlanarBoardPoseRejected:return  # Current OpenCV rejects this numerical degeneracy.
    assert all(error<.001 for error in pose_difference(target,goal))


def test_late_observation_cannot_pass_total_budget():
    nom,K,station,cfg,goal,_,record=scene(offset=(0,0,0))
    now=[0.];alignment=InitialAlignment(nom,K,'rear',station,cfg,clock=lambda:now[0])
    def observe(_):now[0]=cfg['timeout_s']+1;return record(goal),goal
    with pytest.raises(TimeoutError):
        alignment.run(AlignmentPorts(observe,lambda *_:pytest.fail('Unexpected move'),lambda _:None))


def test_capture_rejects_old_exposure_before_issuing_goal(tmp_path,monkeypatch):
    import time
    from types import SimpleNamespace
    from eno_calibration.adapters.sdkpy import capture_worker as module
    capture=module.Capture(ROOT,'rear',tmp_path/'preview',tmp_path/'dataset')
    motion=SimpleNamespace(check=lambda:{'pose':[0.,0.,0.]},
        stationary=lambda seconds=1:(time.monotonic_ns()-int(seconds*1e9),time.monotonic_ns()))
    record=dict(cameras={n:dict(exposure_monotonic_ns=1) for n in capture.config['camera_ids']})
    monkeypatch.setattr(capture,'read_images',lambda _: (record,{}))
    class Probe:
        names=('chassis_left','chassis_right')
        diagnostics={}
        def __init__(self,*_):pass
        def run(self,ports):return ports.observe(.01)
    monkeypatch.setattr(module,'InitialAlignment',Probe)
    with pytest.raises(TimeoutError,match='没有停稳曝光'):
        capture.align_first_station(motion,None)
    assert not json.loads((capture.dataset/'initial_alignment.json').read_text())['aligned']


@pytest.mark.parametrize('align',[False,True])
def test_session_start_uses_visibility_only_when_alignment_is_declared(tmp_path,align):
    import time
    from types import SimpleNamespace
    from eno_calibration.contracts import CaptureSpec
    from eno_calibration.workflow import Session
    names=('chassis_left','chassis_right','head_rear_left','head_rear_right')
    backend=SimpleNamespace(spec=CaptureSpec('rear',names,96,False,align))
    session=Session(backend,None,dict(freshness_seconds=5),root=tmp_path/'sessions',output=tmp_path/'out')
    try:
        session.state='preview'
        session.preview_store.update('frame',dict(timestamp=time.monotonic(),placement_ready=True,
            cameras={n:dict(detected=True,in_guide=False) for n in names}))
        assert session.snapshot()['ready'] is align
        session.preview_store.update('frame',dict(timestamp=time.monotonic(),placement_ready=False,
            cameras={n:dict(detected=True,in_guide=False) for n in names}))
        assert not session.snapshot()['ready']
    finally:session.close()
