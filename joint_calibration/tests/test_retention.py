import json
from pathlib import Path
import numpy as np
from eno_calibration.retention import observation,nominal,finish_session
from eno_calibration.solver import Problem
from eno_calibration.geometry import parent_poses,camera_order
from eno_calibration.storage import write_json


def test_trimmed_inputs_preserve_complete_solver_problem(tmp_path):
    import cv2
    root=Path(__file__).resolve().parents[1]
    n=json.loads((root/'configs/front/nominal.json').read_text())
    names=camera_order(n);K=np.asarray(n['rectified_K'])
    from eno_calibration.checkerboard import object_points
    obj=object_points().astype(float);frames=[]
    for i,q in enumerate(([0,0,0,0],[0,.1,-.1,0])):
        parents=parent_poses(q,n)[0]
        # Visible planar board in the first chassis camera, facing that camera.
        B=np.eye(4);B[:3,:3]=np.diag([1.,-1.,-1.]);B[2,3]=2.
        world=parents[0]@np.asarray(n['cameras'][names[0]])@B
        cameras={}
        for ci,name in enumerate(names):
            T=np.linalg.inv(parents[ci]@np.asarray(n['cameras'][name]))@world
            uv=cv2.projectPoints(obj,cv2.Rodrigues(T[:3,:3])[0],T[:3,3],K,None)[0].reshape(-1,2)
            cameras[name]=dict(accepted=True,object_points=obj.tolist(),pixels=uv.tolist(),exposure=123,debug=[1,2])
        frames.append(dict(id=str(i),board_id=0,split='train' if i==0 else 'validation',q_rad=q,cameras=cameras,odom=[0,0,0],diagnostic='unused'))
    for folder,nn,ff in [('original',n,frames),('minimal',nominal(n),[observation(f) for f in frames])]:
        write_json(tmp_path/folder/'nominal.json',nn)
        write_json(tmp_path/folder/'observations.json',dict(complete=True,frames=ff))
    a,b=Problem(tmp_path/'original'),Problem(tmp_path/'minimal')
    np.testing.assert_array_equal(a.board_initial,b.board_initial)
    for split in ('train','validation'):
        for key in ('q','object','pixels','frame_index','camera_index','board_index'):
            np.testing.assert_array_equal(a.data[split][key],b.data[split][key])
        np.testing.assert_array_equal(a.residual(np.zeros(a.count),split),b.residual(np.zeros(b.count),split))
    assert set(observation(frames[0]))=={'id','board_id','station_id','split','q_rad','cameras'}


def test_cleanup_only_current_session_and_never_follows_asset_symlinks(tmp_path):
    s=tmp_path/'current';s.mkdir();assets=tmp_path/'assets';assets.mkdir();(assets/'model').write_text('unchanged')
    old=tmp_path/'old_failure';old.mkdir();(old/'log').write_text('keep')
    retained = {'dataset/observations.json', 'fit/calibration.json', 'fit/fit_summary.json',
                'fit/waist_scale_candidates.json', 'config/front_calibration.json'}
    for p in retained:
        write_json(s/p,{})
    for p in ['dataset/feedback.json','dataset/images/a.png','fit/trial_0.json','capture.log','preview/front.jpg']:
        f=s/p;f.parent.mkdir(exist_ok=True,parents=True);f.write_text('temporary')
    (s/'preview_scene').symlink_to(assets,target_is_directory=True)
    finish_session(s, state="complete");finish_session(s, state="complete")
    assert {str(p.relative_to(s)) for p in s.rglob('*') if p.is_file()}==retained
    assert (assets/'model').read_text()=='unchanged' and (old/'log').read_text()=='keep'


def test_success_retains_raw_images_intrinsics_and_control_evidence(tmp_path):
    session=tmp_path/'session'
    for name in ('factory_intrinsics.json','camera_exposure.json','hardware.json','plan.json',
                 'sdk_control_config.json','odometry_configuration.json',
                 'station_controller.json','move_geometry.json','shutdown.json'):
        write_json(session/'dataset'/name,{'evidence':name})
    write_json(session/'dataset/observations.json',{'frames':[
        {'id':'001','cameras':{'head_front_left':{'accepted':True}}}]})
    for name in ('raw/images/001/head_front_left.png',
                 'images/001/head_front_left.png','telemetry/run/record.mcap'):
        path=session/'dataset'/name
        path.parent.mkdir(parents=True,exist_ok=True)
        path.write_bytes(b'original-evidence')
    before={p.relative_to(session):p.read_bytes() for p in session.rglob('*') if p.is_file()}
    finish_session(session,state='complete')
    assert {p.relative_to(session):p.read_bytes() for p in session.rglob('*') if p.is_file()}==before
