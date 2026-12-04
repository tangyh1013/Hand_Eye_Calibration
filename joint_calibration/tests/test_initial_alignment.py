"""Known geometry and task sequencing; no DDS or physical motion."""
import json
from pathlib import Path
import cv2
import numpy as np
import pytest
from scipy.spatial.transform import Rotation
from eno_calibration import initial_alignment
from eno_calibration.checkerboard import object_points
from eno_calibration.geometry import make_transform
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


def test_near_frontal_board_uses_refined_stereo_poses():
    nominal, K, station, config, *_ = scene('front')
    alignment = InitialAlignment(nominal, K, 'front', station, config)
    mounts = [np.asarray(nominal['cameras'][name]) for name in alignment.names]
    board_rotation = Rotation.from_euler('yx', [1., -4.], degrees=True).as_matrix()
    board = mounts[0] @ make_transform(board_rotation @ np.diag([1., -1., -1.]), [-.055, .09, 2.03])
    corners = object_points()
    noise = np.random.default_rng(19)
    views = {}
    for name, mount, stretch in zip(alignment.names, mounts, (.003, -.003)):
        camera_from_board = np.linalg.inv(mount) @ board
        rotation = cv2.Rodrigues(camera_from_board[:3, :3])[0]
        pixels = cv2.projectPoints(corners, rotation, camera_from_board[:3, 3], K, None)[0].reshape(-1, 2)
        # Mild rectification residuals on a nearly frontal board bias the IPPE seeds.
        center = pixels.mean(axis=0)
        pixels = center + (pixels - center) * [1 + stretch, 1 - stretch] + noise.normal(0, .12, pixels.shape)
        views[name] = dict(accepted=True, object_points=corners, pixels=pixels)

    _, quality = alignment.estimate(dict(cameras=views), [0., 0., 0.])

    assert quality['pair_rotation_rad'] < np.deg2rad(3.)
    assert quality['pair_translation_m'] < .01
    assert max(quality['selected_pnp_rms_px'].values()) < 1.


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
    monkeypatch.setattr(initial_alignment,'_refined_board_candidates',with_error)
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
        other=transform.copy()
        other[2,3]+=.02
        return [(2.3,transform),(2.32,other)]
    monkeypatch.setattr(initial_alignment,'_refined_board_candidates',ambiguous)
    with pytest.raises(planar_board.PlanarBoardPoseRejected,match='ambiguous'):
        configured.estimate(record(pose),pose)


def test_disagreeing_stereo_does_not_authorize_motion():
    from eno_localization.sources.planar_board import PlanarBoardPoseRejected
    nom,K,station,cfg,_,pose,record=scene()
    bad=record(pose);shifted=record(pose+[.2,0,0]);bad['cameras']['chassis_right']=shifted['cameras']['chassis_right']
    with pytest.raises(PlanarBoardPoseRejected,match='不一致'):
        InitialAlignment(nom,K,'rear',station,cfg).estimate(bad,pose)


@pytest.mark.parametrize('fallback', ['unique', 'ambiguous', 'over_limit'])
def test_stereo_alternative_requires_one_consistent_pair(monkeypatch, fallback):
    from eno_localization.sources import planar_board

    nom,K,station,cfg,goal,pose,record=scene('front')
    alignment = InitialAlignment(nom,K,'front',station,cfg)
    original = planar_board.pose_candidates
    views = record(pose)
    left = views['cameras']['chassis_front_left']

    def candidates(sample, matrix):
        _, T = original(sample, matrix)[0]
        if sample is not left:
            return [(1., T)]
        wrong = T.copy()
        wrong[2,3] += .2
        alternatives = [(1., wrong), (11. if fallback == 'over_limit' else 2., T)]
        if fallback == 'ambiguous':
            other = T.copy()
            other[2,3] += .02
            alternatives.append((3., other))
        return alternatives

    monkeypatch.setattr(initial_alignment, '_refined_board_candidates', candidates)
    if fallback != 'unique':
        with pytest.raises(planar_board.PlanarBoardPoseRejected):
            alignment.estimate(views, pose)
        return
    target, quality = alignment.estimate(views, pose)
    assert quality['selected_pnp_indices'] == {'chassis_front_left': 1, 'chassis_front_right': 0}
    assert max(pose_difference(target, goal)) < .001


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
        stationary_status=lambda **kw:((time.monotonic_ns()-1_000_000_000,time.monotonic_ns()),'停稳'))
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
    report = json.loads((capture.dataset/'initial_alignment.json').read_text())
    assert not report['aligned']
    assert report['last_observation_rejection']['check'] == 'exposure_window'


def test_alignment_accepts_new_exposures_independently_per_camera(tmp_path, monkeypatch):
    import time
    from types import SimpleNamespace
    from eno_calibration.adapters.sdkpy import capture_worker as module

    capture=module.Capture(ROOT,'rear',tmp_path/'preview',tmp_path/'dataset')
    now=time.monotonic_ns()
    motion=SimpleNamespace(check=lambda:{'pose':[0.,0.,0.]},
        stationary_status=lambda **kw:((now-1_000_000_000,now),'停稳'))
    names=('chassis_left','chassis_right')
    stamps=[(now-90_000_000,now-20_000_000),(now-60_000_000,now-10_000_000)]
    frames=iter([dict(cameras={n:dict(exposure_monotonic_ns=t) for n,t in zip(names,pair)}) for pair in stamps])
    monkeypatch.setattr(capture,'read_images',lambda _: (next(frames),{}))

    class Probe:
        def __init__(self,*_):
            self.names=names
            self.diagnostics={}

        def run(self,ports):
            recorded=[]
            for _ in stamps:
                record,_=ports.observe(.1)
                recorded.append(tuple(record['cameras'][name]['exposure_monotonic_ns'] for name in names))
            assert recorded == stamps
            return dict(aligned=True)

    monkeypatch.setattr(module,'InitialAlignment',Probe)
    capture.align_first_station(motion,None)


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
