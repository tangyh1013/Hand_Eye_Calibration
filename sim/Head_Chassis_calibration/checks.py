"""Four-camera visibility, fixed-base invariants and geometric path checks."""

import mujoco
import numpy as np
from scipy.spatial import ConvexHull

from .scene import (BOARD_SIZE, CAMERAS, HOME, WIDTH, HEIGHT, board_points,
                    camera_pose, optical_groups, projections, set_joints)

LOW=np.array([-1.10,-.45,-.50])
HIGH=np.array([-.35,.45,.50])
MAX_STEP=.025
V_MAX,A_MAX=.15,.30


def outline(size=BOARD_SIZE):
    w,h=np.asarray(size)/2
    vertices=np.array([[-w,-h,0],[w,-h,0],[w,h,0],[-w,h,0]])
    return np.concatenate([a+np.linspace(0,1,16,endpoint=False)[:,None]*(b-a)
                           for a,b in zip(vertices,np.roll(vertices,-1,axis=0))])


class Checks:
    def __init__(self,model,data):
        self.model,self.data=model,data
        self.projections=projections()
        self.samples=0
        set_joints(model,data,HOME)
        self.fixed={n:(data.body(n).xpos.copy(),data.body(n).xmat.copy())
                    for n in ('base_link','waist_link1','ground_board')}
        self.bottom={n:camera_pose(data,n) for n in CAMERAS[2:]}
        wheels=np.array([data.body(n).xpos[:2] for n in
                        ('left_front_wheel_link','right_front_wheel_link','left_rear_wheel_link','right_rear_wheel_link')])
        self.support=ConvexHull(wheels).equations

    def check(self,q,rays=True):
        q=np.asarray(q,float)
        if q.shape!=(3,) or not np.isfinite(q).all() or np.any(q<LOW) or np.any(q>HIGH):
            return None,'planning_joint_limit'
        if np.any(q-HOME<self.model.jnt_range[:,0]+.04) or np.any(q-HOME>self.model.jnt_range[:,1]-.04):
            return None,'urdf_joint_limit'
        set_joints(self.model,self.data,q);self.samples+=1
        for name,(p,R) in self.fixed.items():
            np.testing.assert_allclose(self.data.body(name).xpos,p,atol=1e-12)
            np.testing.assert_allclose(self.data.body(name).xmat,R,atol=1e-12)
        for name,(p,R) in self.bottom.items():
            now=camera_pose(self.data,name)
            np.testing.assert_allclose(now[0],p,atol=1e-12)
            np.testing.assert_allclose(now[1],R,atol=1e-12)
        for c in self.data.contact:
            if c.dist < -1e-5:
                names=[self.model.body(self.model.geom_bodyid[g]).name for g in c.geom]
                return None,'collision:'+','.join(names)
        com=self.data.subtree_com[self.model.body('base_link').id,:2]
        margin=float(np.min(-(self.support[:,:2]@com+self.support[:,2])))
        if margin<.04:return None,'static_com_margin'
        points=board_points(self.data)
        edge=board_points(self.data,outline())
        pattern_edge=board_points(self.data,outline([.72,.54]))
        board=self.data.body('ground_board')
        normal=-board.xmat.reshape(3,3)[:,2]
        metrics={}
        for name in CAMERAS:
            position,rotation=camera_pose(self.data,name)
            delta=position-board.xpos
            distance=float(np.linalg.norm(delta))
            cosine=float(normal@(delta/distance))
            if cosine<np.cos(np.deg2rad(60)):return None,name+':incidence'
            projection=self.projections[name]
            try:
                uv=projection.project(points,position,rotation)
                boundary=projection.project(edge,position,rotation)
            except ValueError:
                return None,name+':projection_branch'
            if np.any(boundary<[24,24]) or np.any(boundary>[WIDTH-25,HEIGHT-25]):
                return None,name+':image_boundary'
            grid=uv.reshape(8,11,2)
            spacing=float(min(np.linalg.norm(np.diff(grid,axis=0),axis=2).min(),
                              np.linalg.norm(np.diff(grid,axis=1),axis=2).min()))
            if spacing<10:return None,name+':corner_size'
            if rays:
                # Require the entire printed pattern, including its outer rim,
                # to be clear. Floor rests may cover only the white board margin.
                targets=np.r_[points,pattern_edge]
                directions=targets-position;length=np.linalg.norm(directions,axis=1)
                ids=np.empty(len(targets),np.int32);dist=np.empty(len(targets))
                mujoco.mj_multiRay(self.model,self.data,position,(directions/length[:,None]).ravel(),
                                  optical_groups(name),True,-1,ids,dist,len(targets),4.)
                blocker=(dist>=0)&(dist<length-.0003)
                blocker&=self.model.geom_bodyid[np.maximum(ids,0)]!=board.id
                if np.any(blocker):return None,name+':occlusion'
            metrics[name]={'distance_m':distance,'incidence_deg':float(np.rad2deg(np.arccos(np.clip(cosine,-1,1)))),
                           'min_corner_spacing_px':spacing,'corners_px':uv.tolist(),'outline_px':boundary.tolist()}
        return {'q':q.tolist(),'static_com_margin_m':margin,'cameras':metrics},None

    def path(self,start,end):
        start,end=np.asarray(start),np.asarray(end)
        count=max(2,int(np.ceil(np.abs(end-start).max()/MAX_STEP))+1)
        results=[]
        for u in np.linspace(0,1,count):
            result,reason=self.check(start+u*(end-start))
            if result is None:return None,reason
            results.append(result)
        return results,None


def duration(start,end):
    delta=float(np.max(np.abs(np.asarray(end)-start)))
    return max(1.,1.875*delta/V_MAX,np.sqrt(5.773502692*delta/A_MAX))


def blend(u):
    u=np.clip(u,0.,1.)
    return u*u*u*(10-15*u+6*u*u)
