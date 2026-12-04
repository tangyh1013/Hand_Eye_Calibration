"""Fast optical regression over the full plan; explicitly not a dynamics test."""
from datetime import datetime
from pathlib import Path
import json
import cv2
import numpy as np
from ...paths import output_root
from ...storage import write_json
from ...solver import solve
from ...geometry import pose_error
from ...export import config_for,write_configs
from .generated_scene import generate
from .collector import collect


def run(root,group, *, front_intrinsics=None):
    root=Path(root)
    directory=output_root()/'optical_validation'/(datetime.now().strftime('%Y%m%d-%H%M%S')+'-'+group)
    plan=json.loads((root/'configs'/group/'plan.json').read_text())
    scene=generate(root,group,directory/'scene',plan,front_intrinsics=front_intrinsics)
    collect(scene)
    dataset=scene/'checkerboard/dataset'
    observations=json.loads((dataset/'observations.json').read_text())
    expected=4*len(plan)
    accepted=sum(c['accepted'] for row in observations['frames'] for c in row['cameras'].values())
    if not observations['complete'] or accepted!=expected:
        raise RuntimeError(f'Full-plan board detections {accepted}/{expected}; evidence: {directory}')
    solve(dataset,directory/'fit')
    fit=json.loads((directory/'fit/calibration.json').read_text())
    truth=json.loads((dataset/'truth.json').read_text())
    cfg=config_for(group,fit_path=directory/'fit/calibration.json',
                   nominal_path=dataset/'nominal.json',simulation_only=True)
    write_configs({group:cfg},directory/'config')
    report=dict(physics_stepped=False,scope='MuJoCo optical regression; no control or hardware guarantee',
        stops=len(plan),accepted_images=accepted,expected_images=expected,
        train_rms_px=fit['train']['rms_px'],held_out_rms_px=fit['validation']['rms_px'],
        rank=fit['jacobian_rank'],parameters=fit['parameter_count'],
        mount_errors={n:pose_error(T,truth['cameras'][n]) for n,T in fit['camera_transforms'].items()},
        joint_offset_error_deg=np.rad2deg(np.array(fit['joint_offsets_rad'])-truth['joint_offsets_rad']).tolist())
    first=observations['frames'][0];tiles=[]
    for name,c in first['cameras'].items():
        frame=cv2.imread(str(dataset/c['rectified_image']))
        for pt in np.array(c['pixels']).round().astype(int):cv2.circle(frame,tuple(pt),3,(0,200,60),-1)
        frame=cv2.resize(frame,(640,395));cv2.putText(frame,name,(16,30),cv2.FONT_HERSHEY_SIMPLEX,.7,(0,240,80),2)
        tiles.append(frame)
    cv2.imwrite(str(directory/'four_cameras.png'),np.vstack([np.hstack(tiles[:2]),np.hstack(tiles[2:])]))
    write_json(directory/'report.json',report)
    print(json.dumps(dict(output=str(directory),**report),ensure_ascii=False,indent=2),flush=True)
    return report
