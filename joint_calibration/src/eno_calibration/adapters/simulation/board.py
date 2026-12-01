"""Simulation board geometry; perception has no renderer dependency."""
import numpy as np

def add_checkerboard(spec):
    import mujoco
    R=np.array([[0,0,1],[1,0,0],[0,1,0.]])
    quat=np.empty(4);mujoco.mju_mat2Quat(quat,R.ravel())
    body=spec.worldbody.add_body(name='calibration_checkerboard',pos=[-1.9,.8,.7],quat=quat)
    body.add_geom(name='checkerboard_white_base',type=mujoco.mjtGeom.mjGEOM_BOX,size=[.4,.3,.00005],
                  pos=[0,0,-.00005],rgba=[1,1,1,1],contype=0,conaffinity=0,group=0)
    for row in range(9):
        for col in range(12):
            if (row+col)%2:continue
            body.add_geom(name=f'checker_black_{row}_{col}',type=mujoco.mjtGeom.mjGEOM_BOX,
                size=[.03,.03,.00001],pos=[(col-5.5)*.06,(4-row)*.06,.00001],
                rgba=[0,0,0,1],contype=0,conaffinity=0,group=0)
