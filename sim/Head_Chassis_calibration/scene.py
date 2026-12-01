"""MuJoCo scene with four rigid cameras and a grounded, slightly tilted board."""

import json
from pathlib import Path

import mujoco
import numpy as np

from Offline_calibration.verify_intrinsics.mei import MeiCamera
from sim.common.robot_model import load_fixed_robot
from sim.common.cubemap import FACE_DIRECTIONS, face_rotation
from sim.Head_calibration.view_end_board_setup import add_end_board, rounded_ring, FRAME_DEPTH

HERE=Path(__file__).resolve().parent
PROFILE=HERE/'profiles/head_20261127.json'
CAMERAS=('head_forward_left','head_forward_right','chassis_left','chassis_right')
JOINTS=('waist_joint2','waist_joint3','body_face_joint')
HOME=np.array([-.7,0.,0.])
BOARD_SIZE=np.array([.8,.6])
SQUARE=.06
WIDTH,HEIGHT=1632,1264
OPTICAL_TO_HOUSING=np.array([[0.,0.,1.],[-1.,0.,0.],[0.,-1.,0.]])
x,y=np.meshgrid(np.arange(11)*SQUARE-.30,np.arange(8)*SQUARE-.21)
CORNERS=np.c_[x.ravel(),y.ravel(),np.zeros(88)]


class Projection:
    def __init__(self,record,width=WIDTH,height=HEIGHT):
        native=record if isinstance(record,MeiCamera) else MeiCamera.from_record(record)
        K=native.K.copy();K[0]*=width/native.image_size[0];K[1]*=height/native.image_size[1]
        self.camera=MeiCamera(K,native.D,native.xi,(int(width),int(height)))
        self.width,self.height=width,height

    def project(self,points,position,rotation):
        return self.camera.project_rays((np.asarray(points)-position)@rotation)

    def rays(self):
        x,y=np.meshgrid(np.arange(self.width),np.arange(self.height))
        return self.camera.rays(np.c_[x.ravel(),y.ravel()]).reshape(self.height,self.width,3)


def read_profile():
    return json.loads(PROFILE.read_text())


def board_transform(edge_x=1.25,tilt_deg=80.,lateral=0.):
    angle=np.deg2rad(tilt_deg);c,s=np.cos(angle),np.sin(angle)
    # +Y points down the printed board; printed face looks along local -Z.
    R=np.array([[0,-c,s],[-1,0,0],[0,-s,-c]])
    p=np.array([edge_x+.3*c,lateral,.3*s+.012*c])
    return p,R


def add_camera(body,name,position,rotation):
    for face,direction in FACE_DIRECTIONS.items():
        quat=np.empty(4);mujoco.mju_mat2Quat(quat,(rotation@face_rotation(direction)).ravel())
        body.add_camera(name=f'{name}_{face}',pos=position,quat=quat,fovy=90)


def build_scene(edge_x=1.25,tilt_deg=80.,lateral=0.):
    spec,original,reference=load_fixed_robot()
    spec.modelname='SW1_head_chassis_fixed_base_waist_calibration'
    expected={'waist_joint1':.6,**dict(zip(JOINTS,HOME))}
    expected.update({f'arm_j{i}_{side}':0. for i in range(1,8) for side in ('l','r')})
    for name,value in expected.items():
        if abs(reference.qpos[original.joint(name).qposadr[0]]-value)>1e-10:
            raise ValueError(f'SDK pose2 changed: {name}; revalidate the fixed-camera scene')
    # The loader baked pose2 into body transforms. Retained hinges use delta q.
    for name,home in zip(JOINTS,HOME):
        jid=original.joint(name).id;body=spec.body(original.body(original.jnt_bodyid[jid]).name)
        body.add_joint(name=name,type=mujoco.mjtJoint.mjJNT_HINGE,
                       pos=original.jnt_pos[jid],axis=original.jnt_axis[jid],
                       limited=True,range=original.jnt_range[jid]-home)
    # Adjacent housings overlap at their mechanical pivots in the visual CAD.
    # Exclude only these joint neighbours, retaining nonadjacent collisions.
    # https://mujoco.readthedocs.io/en/3.3.7/XMLreference.html#contact-exclude
    for parent,child in [('waist_link1','waist_link2'),('waist_link2','waist_link3'),
                         ('waist_link3','body_face')]:
        spec.add_exclude(bodyname1=parent,bodyname2=child)
    profile=read_profile()
    for name in CAMERAS:
        eye=name.rsplit('_',1)[-1]
        if name.startswith('head_'):
            T=np.asarray(profile['cameras'][name]['T_body_face_camera'])
            add_camera(spec.body('body_face'),name,T[:3,3],T[:3,:3])
        else:
            add_camera(spec.body(f'chassis_{eye}_front_camera_link'),name,np.zeros(3),OPTICAL_TO_HOUSING)
    # Preserve the photographed palm fixtures as fixed obstacles on the resting arms.
    rounded_ring(spec,'holder_frame',np.array([.112,.112]),np.array([.092,.092]),(.004,.012),FRAME_DEPTH)
    rounded_ring(spec,'holder_collar',[.086,.070],[.070,.054],(.018,.014),.009)
    for side,suffix in (('left','l'),('right','r')):
        add_end_board(spec,spec.body(suffix+'_wrist'),side,np.array([.1,.1]))
    for geom in spec.geoms:
        if geom.group==3:geom.rgba=[.045,.048,.055,1]
        geom.contype=geom.conaffinity=1
        geom.group=0
        if 'camera_link' in geom.parent.name or geom.parent.name.startswith('wrist_camera'):
            geom.group=4;geom.contype=geom.conaffinity=0
            if geom.parent.name.startswith('wrist_camera'):geom.rgba[3]=0
        elif geom.parent.name=='body_face':geom.group=5
        elif geom.parent.name=='chassis_base':geom.group=3
    position,rotation=board_transform(edge_x,tilt_deg,lateral)
    quat=np.empty(4);mujoco.mju_mat2Quat(quat,rotation.ravel())
    board=spec.worldbody.add_body(name='ground_board',pos=position,quat=quat)
    board.add_geom(name='board_backing',type=mujoco.mjtGeom.mjGEOM_BOX,
                   size=[.4,.3,.006],pos=[0,0,.006],rgba=[.94,.94,.91,1],group=2,
                   contype=1,conaffinity=1)
    for row in range(9):
        for col in range(12):
            shade=.015 if (row+col)%2==0 else .94
            board.add_geom(name=f'square_{row}_{col}',type=mujoco.mjtGeom.mjGEOM_BOX,
                size=[.03,.03,.00008],pos=[(col-5.5)*.06,(row-4)*.06,-.00008],
                rgba=[shade,shade,shade,1],group=2,contype=0,conaffinity=0)
    # Floor rests and rear braces; the bottom backing edge touches z=0.
    for side in (-1,1):
        spec.worldbody.add_geom(name=f'board_foot_{side}',type=mujoco.mjtGeom.mjGEOM_BOX,
            size=[.12,.025,.012],pos=[edge_x+.10,lateral+side*.32,.012],
            rgba=[.2,.23,.27,1],contype=1,conaffinity=1,group=2)
    spec.worldbody.add_geom(name='floor',type=mujoco.mjtGeom.mjGEOM_PLANE,
        size=[4,3,.05],rgba=[.22,.26,.30,1],contype=1,conaffinity=1)
    spec.worldbody.add_light(pos=[1,-2,3],dir=[-.1,.5,-1],diffuse=[.65,.65,.65])
    spec.visual.global_.offwidth=1632;spec.visual.global_.offheight=1632
    spec.visual.map.znear=.001
    spec.visual.headlight.ambient[:]=[.35,.35,.35]
    spec.visual.headlight.diffuse[:]=[.55,.55,.55]
    model=spec.compile();data=mujoco.MjData(model);mujoco.mj_forward(model,data)
    assert model.nq==3 and [model.joint(i).name for i in range(3)]==list(JOINTS)
    for name in ('body_face','waist_link1','l_wrist','r_wrist'):
        np.testing.assert_allclose(data.body(name).xpos,reference.body(name).xpos,atol=1e-10)
    return spec,model,data


def set_joints(model,data,absolute):
    data.qpos[:]=np.asarray(absolute)-HOME
    mujoco.mj_fwdPosition(model,data)


def save_scene(spec,model,output):
    """Keep XML for inspection; replay the exact compiled binary model.

    MuJoCo 3.3.7's XML writer rounds real numbers. Binary saving preserves
    the optics/kinematics used to plan and validate every capture.
    https://mujoco.readthedocs.io/en/3.3.7/modeling.html#saving-models
    """
    output=Path(output);output.mkdir(parents=True,exist_ok=True)
    spec.to_file(str(output/'scene.xml'))
    path=output/'scene.mjb'
    mujoco.mj_saveModel(model,str(path))
    return path


def camera_pose(data,name):
    cam=data.camera(name+'_front')
    return cam.xpos.copy(),cam.xmat.reshape(3,3)@np.diag([1.,-1.,-1.])


def board_points(data,local=CORNERS):
    board=data.body('ground_board')
    return np.asarray(local)@board.xmat.reshape(3,3).T+board.xpos


def projections(width=WIDTH,height=HEIGHT):
    profile=read_profile()
    return {name:Projection(profile['cameras']['head_forward_'+name.rsplit('_',1)[-1]]['intrinsics'],width,height)
            for name in CAMERAS}


def optical_groups(name):
    groups=np.ones(6,np.uint8);groups[4]=0
    # Solid CAD housings have no lens holes; omit only the camera's own shell.
    groups[5 if name.startswith('head_') else 3]=0
    return groups
