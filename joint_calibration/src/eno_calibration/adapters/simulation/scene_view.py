"""Third-person visualization of the existing kinematic sampling sequence."""
import time
import cv2
import mujoco
import numpy as np
from scipy.spatial.transform import Rotation, Slerp
from ...live_preview import push

class SceneView:
    def __init__(self,model,data,root,joints,board_pose,destination,roots,physical=False):
        self.physical=physical
        self.model=model;self.data=data;self.root=root;self.joints=joints;self.destination=destination
        self.renderer=mujoco.Renderer(model,height=540,width=960)
        self.option=mujoco.MjvOption()
        self.option.geomgroup[3]=0
        self.option.geomgroup[4]=1  # Show robot shell in overview; sensor options stay unchanged.
        self.camera=mujoco.MjvCamera();mujoco.mjv_defaultCamera(self.camera)
        points=np.array([T[:3,3] for T in roots]+[board_pose[:3,3]])
        self.camera.lookat[:]=(points.min(axis=0)+points.max(axis=0))/2
        self.camera.lookat[2]=.75
        self.camera.distance=max(4.5,float(np.linalg.norm(np.ptp(points,axis=0)))+1.7)
        self.camera.azimuth=45;self.camera.elevation=-22
        self.sequence=0

    def pose(self,T,q):
        self.model.body_pos[self.root]=T[:3,3]
        mujoco.mju_mat2Quat(self.model.body_quat[self.root],T[:3,:3].ravel())
        self.data.qpos[self.joints]=q
        mujoco.mj_forward(self.model,self.data)

    def publish(self,phase,sample,count,total):
        self.renderer.update_scene(self.data,camera=self.camera,scene_option=self.option)
        rgb=self.renderer.render()
        ok,jpeg=cv2.imencode('.jpg',cv2.cvtColor(rgb,cv2.COLOR_RGB2BGR),[cv2.IMWRITE_JPEG_QUALITY,85])
        if not ok:raise RuntimeError('Cannot encode scene view')
        self.sequence+=1
        push(self.destination,'scene',dict(timestamp=time.monotonic(),sequence=self.sequence,
            phase=phase,sample_id=sample['id'],station=int(sample['board_id'])+1,captured=count,total=total,
            physics_stepped=self.physical,world_from_base=self.root_pose().tolist(),q_rad=self.data.qpos[self.joints].tolist()),{'scene':jpeg.tobytes()})

    def root_pose(self):
        if self.physical:
            T=np.eye(4);T[:3,3]=self.data.xpos[self.root];T[:3,:3]=self.data.xmat[self.root].reshape(3,3);return T
        T=np.eye(4);T[:3,3]=self.model.body_pos[self.root]
        T[:3,:3]=Rotation.from_quat(np.roll(self.model.body_quat[self.root],-1)).as_matrix()
        return T

    def transition(self,T,q,sample,count,total,cancelled):
        start_T=self.root_pose();start_q=self.data.qpos[self.joints].copy()
        for phase,duration,move_base in [('底盘移动',1.2,True),('关节调整',.6,False)]:
            if move_base and np.allclose(start_T,T,atol=1e-12):continue
            if not move_base and np.allclose(start_q,q,atol=1e-12):continue
            rotation=Slerp([0,1],Rotation.from_matrix([start_T[:3,:3],T[:3,:3]]))
            started=time.monotonic();steps=round(duration*10)
            for step in range(1,steps+1):
                if cancelled():return False
                u=step/steps;u=u*u*u*(10+u*(-15+6*u))
                pose=T.copy()
                if move_base:
                    pose[:3,3]=(1-u)*start_T[:3,3]+u*T[:3,3];pose[:3,:3]=rotation(u).as_matrix()
                joints=start_q if move_base else (1-u)*start_q+u*q
                self.pose(pose,joints);self.publish(phase,sample,count,total)
                while time.monotonic()<started+duration*step/steps:
                    if cancelled():return False
                    time.sleep(min(.01,max(0,started+duration*step/steps-time.monotonic())))
        self.pose(T,q)
        return not cancelled()

    def close(self):self.renderer.close()
