"""Save four synchronized simulated frames per stop and verify rendered corners."""

import argparse
import hashlib
import json
from pathlib import Path

import cv2
import mujoco
import numpy as np
from scipy.spatial.transform import Rotation

from .scene import CAMERAS, JOINTS, PROFILE, WIDTH, HEIGHT, set_joints
from .checks import Checks
from .plan import DEFAULT_OUTPUT, state
from .render import Renderer, camera_panel, detect_board, overview


def load_plan(path):
    path=Path(path);plan=json.loads(path.read_text())
    if plan.get('format')!='sw1_fixed_base_head_chassis_v1' or plan.get('simulation_only') is not True:
        raise ValueError('Expected a simulation-only head/chassis waist plan')
    if plan['joint_names']!=list(JOINTS):raise ValueError('Unexpected controlled joints')
    scene=path.parent/plan['scene']
    if hashlib.sha256(scene.read_bytes()).hexdigest()!=plan['scene_sha256']:
        raise ValueError('Scene changed after planning')
    if hashlib.sha256(PROFILE.read_bytes()).hexdigest()!=plan['profile_sha256']:
        raise ValueError('Optics profile changed; rebuild the plan')
    if plan.get('mujoco_version')!=mujoco.__version__ or scene.suffix!='.mjb':
        raise ValueError('Rebuild the plan with this MuJoCo version to preserve exact scene precision')
    model=mujoco.MjModel.from_binary_path(str(scene));data=mujoco.MjData(model)
    mujoco.mj_forward(model,data)
    if model.nq!=3 or [model.joint(i).name for i in range(3)]!=list(JOINTS):
        raise ValueError('Scene no longer fixes the base and arms')
    return plan,model,data


def save_image(path,rgb):
    path=Path(path);path.parent.mkdir(parents=True,exist_ok=True)
    if not cv2.imwrite(str(path),cv2.cvtColor(rgb,cv2.COLOR_RGB2BGR),[cv2.IMWRITE_PNG_COMPRESSION,3]):
        raise IOError(f'Could not write {path}')


def coverage_figure(plan,output):
    tiles=[];stats={}
    for name in CAMERAS:
        mask=np.zeros((HEIGHT,WIDTH),np.uint8)
        for capture in plan['captures']:
            corners=np.asarray(capture['metrics']['cameras'][name]['corners_px'],np.float32)
            cv2.fillConvexPoly(mask,np.rint(cv2.convexHull(corners)).astype(np.int32),1)
        base=np.full((HEIGHT,WIDTH,3),[42,47,54],np.uint8)
        base[mask!=0]=[59,174,83]
        for capture in plan['captures']:
            if capture['split']=='validation':
                corners=np.asarray(capture['metrics']['cameras'][name]['corners_px'],np.float32)
                cv2.polylines(base,[np.rint(cv2.convexHull(corners)).astype(np.int32)],True,(240,195,62),2)
        stats[name]=100*float(mask.mean())
        tile=cv2.resize(base,(640,496));label=np.full((46,640,3),[24,32,42],np.uint8)
        cv2.putText(label,f'{name} | corner-hull union {stats[name]:.1f}%',(10,29),cv2.FONT_HERSHEY_SIMPLEX,.58,(240,242,245),1,cv2.LINE_AA)
        tiles.append(np.vstack([label,tile]))
    save_image(output/'coverage.png',np.vstack([np.hstack(tiles[:2]),np.hstack(tiles[2:])]))
    return stats


def capture(path):
    cv2.setNumThreads(2)
    path=Path(path);output=path.parent
    plan,model,data=load_plan(path);checks=Checks(model,data)
    records=[];all_detected=True;all_matched=True
    renderer=Renderer(model)
    try:
        with (output/'frames.jsonl').open('w') as log:
            for sample in plan['captures']:
                q=sample['metrics']['q'];metrics,reason=checks.check(q)
                if metrics is None:raise RuntimeError(f'Capture {sample["id"]}: {reason}')
                set_joints(model,data,q);data.time=sample['capture_time_s']
                actual=state(data,q)
                for key in ('T_base_body_face','T_base_board','T_base_waist_link1'):
                    np.testing.assert_allclose(actual[key],sample['state'][key],atol=1e-12,rtol=0)
                for name in CAMERAS:
                    np.testing.assert_allclose(actual['T_base_camera'][name],sample['state']['T_base_camera'][name],atol=1e-12,rtol=0)
                images={};verification={};paths={};digests={}
                for name in CAMERAS:
                    # No mj_step or qpos mutation between these four renders.
                    image=renderer.image(data,name);images[name]=image
                    relative=Path('images')/name/f'{sample["id"]:03d}.png'
                    save_image(output/relative,image)
                    paths[name]=str(relative)
                    digests[name]=hashlib.sha256((output/relative).read_bytes()).hexdigest()
                    verification[name]=detect_board(image,metrics['cameras'][name]['corners_px'])
                    all_detected&=verification[name]['detected']
                    verification[name]['matches_large_board']=bool(verification[name]['detected'] and
                        verification[name]['rms_px']<1.0 and verification[name]['max_px']<3.0)
                    all_matched&=verification[name]['matches_large_board']
                record={'capture_id':sample['id'],'split':sample['split'],
                        'simulation_time_s':data.time,'same_state_four_camera_capture':True,
                        'image_size':[WIDTH,HEIGHT],'images':paths,'image_sha256':digests,
                        'state':actual,'corner_validation':verification}
                log.write(json.dumps(record)+'\n');log.flush();records.append(record)
                if sample['id'] in (0,12,24,36,47):
                    title=f'SIMULATION | Stop {sample["id"]+1:02d}/{len(plan["captures"])} | base + bottom cameras fixed'
                    save_image(output/f'four_cameras_{sample["id"]:03d}.png',camera_panel(images,metrics['cameras'],title))
                    save_image(output/f'overview_{sample["id"]:03d}.png',overview(model,data))
                errors=[f'{v.get("rms_px",float("inf")):.2f}' for v in verification.values()]
                print(f'[capture] {sample["id"]+1:02d}/{len(plan["captures"])} | corners RMS px: '+', '.join(errors),flush=True)
    finally:renderer.close()
    summary={'format':'sw1_head_chassis_sim_validation_v1','simulation_only':True,
             'capture_count':len(records),'image_count':len(records)*4,'all_images_detected_88_corners':bool(all_detected),
             'all_images_match_large_board':bool(all_matched),
             'render_corner_gates':{'rms_below_px':1.0,'maximum_below_px':3.0},
             'geometry':plan['geometry_validation'],'cameras':{}}
    coverage=coverage_figure(plan,output)
    for name in CAMERAS:
        detections=[r['corner_validation'][name] for r in records]
        metrics=[p['metrics']['cameras'][name] for p in plan['captures']]
        poses=np.array([r['state']['T_base_camera'][name] for r in records])
        rms=[x['rms_px'] for x in detections if x['detected']]
        rotations=Rotation.from_matrix(poses[0,:3,:3].T@poses[:,:3,:3]).as_rotvec()
        summary['cameras'][name]={'detected_images':sum(x['detected'] for x in detections),
            'corner_rms_px_range':[min(rms),max(rms)] if rms else None,
            'distance_m_range':[min(x['distance_m'] for x in metrics),max(x['distance_m'] for x in metrics)],
            'min_corner_spacing_px':min(x['min_corner_spacing_px'] for x in metrics),
            'position_span_xyz_m':np.ptp(poses[:,:3,3],axis=0).tolist(),
            'rotation_vector_singular_values_rad':np.linalg.svd(rotations-rotations.mean(0),compute_uv=False).tolist(),
            'max_position_change_m':float(np.linalg.norm(poses[:,:3,3]-poses[0,:3,3],axis=1).max()),
            'max_rotation_change_deg':float(np.rad2deg(np.linalg.norm(rotations,axis=1).max())),
            'corner_hull_coverage_percent':coverage[name]}
    summary['joint_range_deg']=np.rad2deg(np.stack([np.min([p['metrics']['q'] for p in plan['captures']],0),
                                                   np.max([p['metrics']['q'] for p in plan['captures']],0)])).tolist()
    (output/'validation_summary.json').write_text(json.dumps(summary,indent=2)+'\n')
    if not (all_detected and all_matched):raise RuntimeError('Some rendered boards failed corner detection/matching; inspect frames.jsonl')
    print(f'[verified] {len(records)*4} images, all with 88 detected corners',flush=True)
    return summary


def legacy_main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--plan',type=Path,default=DEFAULT_OUTPUT/'trajectory.json')
    capture(parser.parse_args().plan)


def main():
    import sys
    from .front_sim import main as front_main
    front_main([*sys.argv[1:],'--validate'])


if __name__=='__main__':main()
