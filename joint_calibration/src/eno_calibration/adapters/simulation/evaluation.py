"""Evaluation only: simulator truth never participates in fitting or capture."""
import json
from pathlib import Path
import numpy as np
from eno_calibration.geometry import camera_order,parent_poses,pose_error
def evaluate(root,folder,group):
 root,folder=Path(root),Path(folder)
 observations=json.loads((folder/'observations.json').read_text())
 if not observations['complete'] or not observations.get('physics_stepped'):raise ValueError('Evaluation requires complete physical simulation observations')
 nominal=json.loads((folder/'nominal.json').read_text());fit=json.loads((folder/'fit/calibration.json').read_text());truth=json.loads((root/'assets/simulation'/group/'checkerboard/dataset/truth.json').read_text())
 names=camera_order(nominal);plan=json.loads((root/'configs'/group/'plan.json').read_text());q=np.array([r['q_rad'] for r in plan if r['split']=='validation'])
 actual=parent_poses(q,nominal)@np.array([truth['cameras'][n] for n in names])[None]
 estimate=parent_poses(q+fit['joint_offsets_rad'],nominal)@np.array([fit['camera_transforms'][n] for n in names])[None]
 # Same near-range optical rays for baseline and candidate; no image noise or PnP error.
 pts=np.array([[x*z,y*z,z,1.] for z in (.3,.5,.8,1.2) for x in (-.15,0,.15) for y in (-.1,0,.1)])
 delta=np.einsum('ncij,pj->ncpi',estimate-actual,pts)[...,:3]*1000
 per={}
 for c,n in enumerate(names):
  e=np.linalg.norm(delta[:,c],axis=-1);xy=np.linalg.norm(delta[:,c,:,:2],axis=-1)
  per[n]=dict(mount_error=pose_error(fit['camera_transforms'][n],truth['cameras'][n]),near_range_point_error_mm=dict(rms=float(np.sqrt(np.mean(e*e))),max=float(e.max()),xy_rms=float(np.sqrt(np.mean(xy*xy))),xy_max=float(xy.max())))
 return dict(evaluation_q_rad=q.tolist(),optical_points_m=pts[:,:3].tolist(),point_errors_mm=np.linalg.norm(delta,axis=-1).tolist(),sample_ids=[r['id'] for r in plan if r['split']=='validation'],depths_m=[.3,.5,.8,1.2],cameras=per,train_rms_px=fit['train']['rms_px'],held_out_rms_px=fit['validation']['rms_px'],jacobian_rank=fit['jacobian_rank'],parameter_count=fit['parameter_count'],scope='Simulation extrinsic-induced point transformation error over fixed held-out joint poses and optical depths 0.3/0.5/0.8/1.2m; excludes image/PnP/control/real-hardware error. Physics joint offset truth is zero.',joint_offsets_rad=fit['joint_offsets_rad'])


def compare(baseline,candidate):
    if baseline['sample_ids']!=candidate['sample_ids'] or baseline['depths_m']!=candidate['depths_m'] or list(baseline['cameras'])!=list(candidate['cameras']):
        raise ValueError('Accuracy comparison requires identical evaluation samples and camera ordering')
    for key in ('evaluation_q_rad','optical_points_m'):
        if baseline[key]!=candidate[key]:raise ValueError('Accuracy comparison requires identical evaluation geometry')
    a,b=np.asarray(candidate['point_errors_mm']),np.asarray(baseline['point_errors_mm'])
    if a.shape!=b.shape or not np.isfinite(a).all() or not np.isfinite(b).all():raise ValueError('Invalid pointwise error arrays')
    change=a-b
    mount={n:candidate['cameras'][n]['mount_error']['translation_mm']-baseline['cameras'][n]['mount_error']['translation_mm'] for n in baseline['cameras']}
    return dict(max_point_error_increase_mm=float(change.max()),mount_translation_increase_mm=mount,
                within_2mm=bool(change.max()<=2 and max(mount.values())<=2))
