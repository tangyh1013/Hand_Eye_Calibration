"""Build preview scenes from the installed SDK model, without external MJB bundles.

This is a kinematic preview/optical verification model. Capture uses physics_sim
and measured SDK feedback. Both builders load the SDK's complete robot model.
"""
import hashlib
import json
from pathlib import Path
import mujoco
import numpy as np
from eno_mujoco.stereo_camera import add_cameras
from ...geometry import JOINTS, camera_order, make_transform
from ...storage import write_json
from .board import add_checkerboard
from .april_pattern import add_aprilboard
from .intrinsics import detector_intrinsics, render_intrinsics


def generate(root, group, scene, plan, *, face_size=2048, front_intrinsics=None):
    from example.sim import se1_mujoco_sim as sdk_sim
    root=Path(root);scene=Path(scene);scene.mkdir(parents=True)
    assets=root/'assets/simulation'/group
    cfg=json.loads((assets/'render_config.json').read_text())
    cfg['render_face_size']=face_size
    cfg['root_body']='chassis_base'
    write_json(scene/'shared_poses.json',plan)
    for variant in ('checkerboard','apriltag'):
        destination=scene/variant
        (destination/'dataset').mkdir(parents=True)
        nominal=json.loads((assets/variant/'dataset/nominal.json').read_text())
        cfg['optics_by_camera'] = render_intrinsics(root, camera_order(nominal), cfg, front_intrinsics)
        nominal['native_intrinsics'] = {
            name: detector_intrinsics(nominal['detector'], lens)
            for name, lens in cfg['optics_by_camera'].items()
        }
        actual=json.loads((assets/variant/'dataset/truth.json').read_text())
        camera_cfg=dict(parent_body='chassis_base',cameras={})
        for name,T in actual['cameras'].items():
            T=np.array(T)
            camera_cfg['cameras'][name]=dict(parent_body=nominal['camera_parents'][name],
                parent_from_optical=dict(rotation=T[:3,:3].tolist(),position_m=T[:3,3].tolist()))
        original=sdk_sim._add_hand_actuators
        added=False
        def add(spec, hand, urdf):
            nonlocal added
            original(spec,hand,urdf)
            if added:return
            added=True
            # Kinematic preview only: the real physics builder keeps the free base.
            for joint in list(spec.joints):
                if joint.type==mujoco.mjtJoint.mjJNT_FREE:spec.delete(joint)
            (add_checkerboard if variant=='checkerboard' else add_aprilboard)(spec)
            add_cameras(spec,camera_cfg)
            spec.visual.global_.offwidth=max(face_size,960)
            spec.visual.global_.offheight=max(face_size,540)
        sdk_sim._add_hand_actuators=add
        try:
            model=sdk_sim._load_robot_model(sdk_sim.DEFAULT_XML_PATH)
        finally:
            sdk_sim._add_hand_actuators=original
        data=mujoco.MjData(model)
        mujoco.mj_forward(model,data)
        # Derive nominal FK from exactly the loaded joints (not a cached URDF revision).
        parent=model.body('chassis_base').id;chain=[]
        for old in nominal['chain']:
            joint=model.joint(old['name']);body=int(joint.bodyid[0])
            P=make_transform(data.xmat[parent].reshape(3,3),data.xpos[parent])
            C=make_transform(data.xmat[body].reshape(3,3),data.xpos[body])
            chain.append(dict(old,parent_from_body_zero=(np.linalg.inv(P)@C).tolist(),
                axis=joint.axis.tolist(),center=joint.pos.tolist(),
                reference_qpos=float(model.qpos0[int(joint.qposadr[0])]),limits_rad=joint.range.tolist()))
            parent=body
        nominal['chain']=chain
        nominal['model_source']='SDK complete se1_mujoco_sim model; generated preview'
        for name,q in sdk_sim.DEFAULT_JOINT_POS.items():
            data.qpos[model.joint(name).qposadr[0]]=q
        # Shells in legacy CAD lack optical apertures. Hide only in sensor rendering;
        # the overview keeps the complete robot. This is not an occlusion measurement.
        hidden=[]
        for i in range(model.ngeom):
            name=model.body(int(model.geom_bodyid[i])).name
            if name in ('chassis_base','waist_link1','body_face'):
                hidden.append(dict(id=i,body=name))
        cfg['hidden_shell_geoms']=hidden
        root_height=float(model.body('chassis_base').pos[2])
        for row in plan:
            T=np.array(actual['world_from_base_root'][row['id']])
            T[2,3]+=root_height
            actual['world_from_base_root'][row['id']]=T.tolist()
            model.body('chassis_base').pos[:]=T[:3,3]
            mujoco.mju_mat2Quat(model.body('chassis_base').quat,T[:3,:3].ravel())
            data.qpos[[model.joint(n).qposadr[0] for n in JOINTS]]=actual['actual_q_rad'][row['id']]
            mujoco.mj_forward(model,data)
            body=data.body('chassis_base')
            B=make_transform(body.xmat.reshape(3,3),body.xpos)
            actual['boards'][str(row['board_id'])]=(np.linalg.inv(B)@np.array(actual['world_from_board'])).tolist()
        path=destination/'inspection_model.mjb'
        mujoco.mj_saveModel(model,str(path),None)
        np.save(destination/'default_qpos.npy',data.qpos)
        write_json(destination/'dataset/nominal.json',nominal)
        write_json(destination/'dataset/truth.json',actual)
        write_json(destination/'model_provenance.json',dict(
            source=str(sdk_sim.DEFAULT_XML_PATH),mujoco=mujoco.__version__,
            sha256=hashlib.sha256(path.read_bytes()).hexdigest(),
            physics_stepped=False,generated=True,external_frozen_model=False))
    write_json(scene/'render_config.json',cfg)
    return scene
