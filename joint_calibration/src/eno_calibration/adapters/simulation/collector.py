"""Generate AprilTag observations in the frozen checkerboard scene and pose schedule."""
import os
os.environ.setdefault('MUJOCO_GL','egl')
import sys,json,argparse,importlib.util,time,hashlib,fcntl
from pathlib import Path
import cv2,numpy as np,mujoco
from scipy.spatial.transform import Rotation
from ...geometry import JOINTS, make_transform, fk, parent_poses, camera_order
from .april_pattern import object_points as april_points
from ...checkerboard import object_points as checker_points, detect as detect_checker

cv2.setNumThreads(2)
def collect(scene, *, variant='checkerboard', batch_size=None, fresh=False,
            preview=False, on_frame=None, cancelled=lambda:False, scene_view=None):
    """Own renderer/lock for one call; preview never contributes observations."""
    from types import SimpleNamespace
    args=SimpleNamespace(variant=variant,batch_size=batch_size,fresh=fresh)
    HERE=Path(scene)
    SCENE=HERE
    OUT=SCENE/args.variant/('fresh_dataset' if args.fresh else 'dataset')
    cfg=json.loads((HERE/'render_config.json').read_text());size=cfg['render_face_size']
    with (OUT/'collection.lock').open('a') as collection_lock:
        fcntl.flock(collection_lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        existing=json.loads((OUT/'observations.json').read_text()) if (OUT/'observations.json').exists() else {'complete':False,'frames':[]}
        if existing['complete']:return existing
        for name in ['raw','rectified']:(OUT/name).mkdir(exist_ok=True)
        nom=json.loads((OUT/'nominal.json').read_text());truth=json.loads((OUT/'truth.json').read_text())
        CAMERAS=camera_order(nom)
        samples=json.loads((HERE/('fresh_poses.json' if args.fresh else 'shared_poses.json')).read_text())
        from .mei import MeiCubemap
        from ...rectification import BoardPose
        rectifiers = {n: BoardPose(nom.get('native_intrinsics', {}).get(n, nom['detector'])) for n in CAMERAS}
        for rectifier in rectifiers.values():
            params=rectifier.detector.getDetectorParameters();params.minDistanceToBorder=6;rectifier.detector.setDetectorParameters(params)
        model=mujoco.MjModel.from_binary_path(str(SCENE/args.variant/'inspection_model.mjb'));data=mujoco.MjData(model)
        data.qpos[:]=np.load(SCENE/args.variant/'default_qpos.npy')
        reference=mujoco.MjModel.from_binary_path(str(SCENE/('apriltag' if args.variant=='checkerboard' else 'checkerboard')/'inspection_model.mjb'))
        matching={'cameras':{},'joints':{},'lighting':{}}
        for name in CAMERAS:
            max_delta=0.
            for face in range(6):
                a=model.camera(f'eno_{name}_face_{face}');b=reference.camera(f'eno_{name}_face_{face}')
                max_delta=max(max_delta,float(np.max(np.abs(a.pos-b.pos))),float(np.max(np.abs(a.quat-b.quat))))
                if max_delta>1e-12:raise ValueError('Camera mismatch '+name)
            matching['cameras'][name]=max_delta
            c=model.camera(f'eno_{name}_face_0')
            actual=make_transform(Rotation.from_quat(np.roll(c.quat,-1)).as_matrix()@np.diag([1,-1,-1]),c.pos)
            if not np.allclose(actual,truth['cameras'][name],atol=1e-12,rtol=0):raise ValueError('Camera truth mismatch')
        for name in JOINTS:
            a=model.joint(name);b=reference.joint(name)
            err=max(float(np.max(np.abs(a.axis-b.axis))),float(np.max(np.abs(a.pos-b.pos))),float(np.max(np.abs(a.range-b.range))))
            if err>1e-12:raise ValueError('Joint mismatch')
            matching['joints'][name]=err
        for field in ['light_pos','light_dir','light_ambient','light_diffuse','light_specular']:
            a=getattr(model,field);b=getattr(reference,field)
            err=float(np.max(np.abs(a-b))) if a.size else 0.
            if err>1e-12:raise ValueError('Light mismatch')
            matching['lighting'][field]=err
        model.vis.global_.offwidth=max(size,960) if scene_view is not None else size;model.vis.global_.offheight=max(size,540) if scene_view is not None else size;model.vis.map.znear=.025/model.stat.extent
        option=mujoco.MjvOption();option.geomgroup[3]=0
        for hidden in cfg['hidden_shell_geoms']:
            assert model.body(int(model.geom_bodyid[hidden['id']])).name==hidden['body']
            model.geom_group[hidden['id']]=4
        option.geomgroup[4]=0
        sensor=mujoco.mj_name2id(model,mujoco.mjtObj.mjOBJ_MESH,'chassis_rear_stereo_visual')
        for g in range(model.ngeom):
            if model.geom_type[g]==mujoco.mjtGeom.mjGEOM_MESH and model.geom_dataid[g]==sensor:model.geom_group[g]=5
        option.geomgroup[5]=0
        # Resolution-specific rendering config was frozen before collection.
        maps={n:MeiCubemap(cfg,cfg.get('optics_by_camera', {}).get(n,cfg['cameras']['chassis_left']['intrinsics'])) for n in CAMERAS}
        adr=[model.joint(n).qposadr[0] for n in JOINTS];base=model.body('chassis_base').id;head=model.body('body_face').id;board=model.body('docking_apriltag' if args.variant=='apriltag' else 'calibration_checkerboard').id
        rows=existing['frames'];done={r['id'] for r in rows};new_count=0;maximum_fk_error=0.;start=time.monotonic()
        renderer=mujoco.Renderer(model,height=size,width=size)
        fixed_world_board=np.array(truth['world_from_board']);root=model.body(cfg.get('root_body','base_link')).id
        assert model.body(root).parentid[0]==0
        overview=None
        try:
            if scene_view is not None:
                from .scene_view import SceneView
                model.body_pos[board]=fixed_world_board[:3,3]
                mujoco.mju_mat2Quat(model.body_quat[board],fixed_world_board[:3,:3].ravel())
                overview=SceneView(model,data,root,adr,fixed_world_board,scene_view,
                    [np.array(truth['world_from_base_root'][x['id']]) for x in samples])
                first=samples[0]
                overview.pose(np.array(truth['world_from_base_root'][first['id']]),np.array(truth['actual_q_rad'][first['id']]))
                overview.publish('预览',first,len(rows),len(samples))
            import itertools
            for sample in (itertools.repeat(samples[0]) if preview else samples):
                if cancelled(): break
                if sample['id'] in done:continue
                actual=np.array(truth['actual_q_rad'][sample['id']])
                if not np.allclose(actual,np.array(sample['q_rad'])+truth['joint_offsets_rad'],atol=1e-14,rtol=0):raise ValueError('Pose mismatch')
                if not all(j['limits_rad'][0]<=v<=j['limits_rad'][1] for j,v in zip(nom['chain'],actual)):raise ValueError('Joint limit')
                root_T=np.array(truth['world_from_base_root'][sample['id']])
                if overview is not None and not preview:
                    if not overview.transition(root_T,actual,sample,len(rows),len(samples),cancelled):break
                model.body_pos[root]=root_T[:3,3]
                mujoco.mju_mat2Quat(model.body_quat[root],root_T[:3,:3].ravel())
                data.qpos[adr]=actual;mujoco.mj_forward(model,data)
                B=make_transform(data.xmat[base].reshape(3,3),data.xpos[base]);H=make_transform(data.xmat[head].reshape(3,3),data.xpos[head])
                parents=parent_poses(actual,nom)[0]
                delta=0.
                for ci,cam in enumerate(CAMERAS):
                    pid=model.body(nom['camera_parents'][cam]).id
                    P=make_transform(data.xmat[pid].reshape(3,3),data.xpos[pid])
                    delta=max(delta,float(np.max(np.abs(parents[ci]-np.linalg.inv(B)@P))))
                maximum_fk_error=max(maximum_fk_error,delta)
                if delta>1e-9:raise ValueError('FK mismatch')
                world_board=fixed_world_board
                assert np.allclose(np.linalg.inv(B)@world_board,truth['boards'][str(sample['board_id'])],atol=1e-12,rtol=0)
                model.body_pos[board]=world_board[:3,3]
                quat=np.empty(4);mujoco.mju_mat2Quat(quat,world_board[:3,:3].ravel());model.body_quat[board]=quat
                mujoco.mj_forward(model,data)
                if overview is not None:overview.publish('预览' if preview else '采集中',sample,len(rows),len(samples))
                record=dict(sample,cameras={}); images={}
                for name in CAMERAS:
                    if cancelled(): break
                    rectifier = rectifiers[name]
                    def face(i):
                        renderer.update_scene(data,camera=f'eno_{name}_face_{i}',scene_option=option)
                        return renderer.render()
                    rgb=maps[name].render(face);raw=cv2.cvtColor(rgb,cv2.COLOR_RGB2BGR);rect=cv2.remap(raw,*rectifier.maps,cv2.INTER_LINEAR)
                    markers=[];details={}
                    if args.variant=='apriltag':
                        corners,ids,_=rectifier.detector.detectMarkers(cv2.cvtColor(rect,cv2.COLOR_BGR2GRAY))
                        markers=[] if ids is None else [{'id':int(i),'raw_detector_pixels':c.reshape(4,2).tolist(),
                            'pixels':(c.reshape(4,2)-.5).tolist()} for i,c in zip(ids.ravel(),corners) if 0<=i<12]
                        duplicate=len({m['id'] for m in markers})!=len(markers);accepted=len(markers)>=2 and not duplicate
                        obj=np.concatenate([april_points(m['id']) for m in markers]).tolist() if accepted else []
                        pixels=np.concatenate([m['pixels'] for m in markers]).tolist() if accepted else []
                        reason='accepted' if accepted else 'duplicate_id' if duplicate else 'fewer_than_two_tags'
                    else:
                        points,details=detect_checker(cv2.cvtColor(rect,cv2.COLOR_BGR2GRAY))
                        accepted=points is not None;reason=details['reason']
                        obj=checker_points().tolist() if accepted else [];pixels=points.tolist() if accepted else []
                    raw_path=f'raw/{sample["id"]}_{name}.png';rect_path=f'rectified/{sample["id"]}_{name}.png'
                    images[name]=rect
                    if not preview:
                        if not cv2.imwrite(str(OUT/raw_path),raw) or not cv2.imwrite(str(OUT/rect_path),rect):
                            raise OSError('Cannot write capture image')
                    record['cameras'][name]={'accepted':accepted,'reason':reason,'detection':details,
                      'object_points':obj,'pixels':pixels,'markers':markers,'raw_image':raw_path,'rectified_image':rect_path}
                if cancelled(): break
                if on_frame is not None: on_frame(record,images,len(rows)+1,len(samples))
                if preview: continue
                rows.append(record);new_count+=1
                (OUT/'observations.json').write_text(json.dumps({'complete':False,'frames':rows},indent=2))
                print(f'{len(rows)}/{len(samples)} '+str([len(c['pixels']) for c in record['cameras'].values()]),flush=True)
                if args.batch_size is not None and new_count>=args.batch_size:break
        finally:
            try:
                if overview is not None:overview.close()
            finally:
                renderer.close()
            matching.update(fk_max_absolute_error=maximum_fk_error,frames=len(rows),complete=len(rows)==len(samples),
                            batch_elapsed_seconds=time.monotonic()-start,physics_stepped=False,near_clip_m=.025,
                            render_face_size=size,image_dimensions=[cfg['width'],cfg['height']],image_noise_added=False,hidden_shell_geoms=cfg['hidden_shell_geoms'],minDistanceToBorder=6,board_stationary=True,base_stationary=False,base_stationary_within_board_id=True,evaluation_only=args.fresh,world_from_board=fixed_world_board.tolist())
            (OUT/'collection_status.json').write_text(json.dumps(matching,indent=2))
        if preview: return None
        (OUT/'observations.json').write_text(json.dumps({'complete':len(rows)==len(samples),'frames':rows,
            'pixel_convention':'AprilTag corners -0.5px; checkerboard SB unshifted; prior independent convention checks retained'},indent=2))
