"""Render calibrated Mei images from rigid MuJoCo cubemap cameras."""

import cv2
import mujoco
import numpy as np

from sim.common.cubemap import FACE_DIRECTIONS, face_rotation
from .scene import CAMERAS, WIDTH, HEIGHT, optical_groups, projections


class Renderer:
    def __init__(self,model,width=WIDTH,height=HEIGHT,face_size=1280,camera_projections=None):
        self.width,self.height=width,height
        self.maps={}
        optics=camera_projections or {eye:projections(width,height)['head_forward_'+eye] for eye in ('left','right')}
        for eye,projection in optics.items():
            rays=projection.rays()
            selected=np.argmax(rays@np.array(list(FACE_DIRECTIONS.values())).T,axis=-1)
            maps=[]
            for index,(face,direction) in enumerate(FACE_DIRECTIONS.items()):
                mask=selected==index
                if not mask.any():continue
                p=rays[mask]@face_rotation(direction);depth=-p[:,2]
                uv=np.c_[face_size/2*p[:,0]/depth+(face_size-1)/2,
                         -face_size/2*p[:,1]/depth+(face_size-1)/2]
                shape=(int(np.ceil(len(uv)/1024)),1024)
                uv=np.pad(uv,((0,shape[0]*shape[1]-len(uv)),(0,0)),mode='edge').reshape(*shape,2)
                maps.append((face,mask,uv[...,0].astype(np.float32),uv[...,1].astype(np.float32)))
            self.maps[eye]=maps
        self.backend=mujoco.Renderer(model,width=face_size,height=face_size)
        self.option=mujoco.MjvOption();self.option.sitegroup[:]=0

    def image(self,data,name):
        self.option.geomgroup[:]=optical_groups(name)
        image=np.zeros((self.height,self.width,3),np.uint8)
        key=name if name in self.maps else name.rsplit('_',1)[-1]
        for face,mask,u,v in self.maps[key]:
            self.backend.update_scene(data,camera=name+'_'+face,scene_option=self.option)
            sample=cv2.remap(self.backend.render(),u,v,cv2.INTER_LINEAR,borderMode=cv2.BORDER_REPLICATE)
            image[mask]=sample.reshape(-1,3)[:mask.sum()]
        return image

    def close(self):
        self.backend.close()


def camera_panel(images,metrics=None,title='SIMULATION | fixed base / moving upper waist',names=CAMERAS):
    tiles=[]
    for name in names:
        tile=cv2.resize(images[name],(640,496))
        if metrics:
            uv=np.asarray(metrics[name]['outline_px'])*[640/WIDTH,496/HEIGHT]
            cv2.polylines(tile,[np.rint(uv).astype(np.int32)],True,(55,230,130),2,cv2.LINE_AA)
        strip=np.full((48,640,3),[24,32,42],np.uint8)
        label=name.replace('_',' ').upper()
        if metrics:label+=f" | {metrics[name]['min_corner_spacing_px']:.1f} px/cell"
        cv2.putText(strip,label,(12,30),cv2.FONT_HERSHEY_SIMPLEX,.55,(235,240,245),1,cv2.LINE_AA)
        tiles.append(np.vstack([strip,tile]))
    canvas=np.vstack([np.hstack(tiles[:2]),np.hstack(tiles[2:])])
    banner=np.full((44,1280,3),[24,32,42],np.uint8)
    cv2.putText(banner,title,(12,29),cv2.FONT_HERSHEY_SIMPLEX,.65,(240,242,245),1,cv2.LINE_AA)
    return np.vstack([banner,canvas])


def overview_options(option=None):
    """Show the complete robot in external views, including shell groups 3/5.

    MuJoCo defaults to hiding groups 3-5. Camera views selectively hide their
    own solid CAD shell through optical_groups(); external views must show it.
    """
    if option is None:
        option=mujoco.MjvOption()
    option.geomgroup[:]=1
    option.geomgroup[4]=0
    option.sitegroup[:]=0
    return option


def overview(model,data,width=1280,height=800):
    camera=mujoco.MjvCamera();camera.lookat[:]=[.55,0,.60]
    camera.distance=2.6;camera.azimuth=70;camera.elevation=-20
    option=overview_options()
    with mujoco.Renderer(model,width=width,height=height) as renderer:
        renderer.update_scene(data,camera=camera,scene_option=option)
        return renderer.render()


def detect_board(image,expected):
    """Detect image corners inside the large-board ROI, disambiguating palm boards."""
    expected=np.asarray(expected)
    low=np.maximum(np.floor(expected.min(0)-50),[0,0]).astype(int)
    high=np.minimum(np.ceil(expected.max(0)+50),[image.shape[1],image.shape[0]]).astype(int)
    gray=cv2.cvtColor(image[low[1]:high[1],low[0]:high[0]],cv2.COLOR_RGB2GRAY)
    ok,corners=cv2.findChessboardCornersSB(gray,(11,8),flags=cv2.CALIB_CB_NORMALIZE_IMAGE|cv2.CALIB_CB_EXHAUSTIVE|cv2.CALIB_CB_ACCURACY)
    if not ok:return {'detected':False,'roi_xyxy':np.r_[low,high].tolist()}
    grid=corners.reshape(8,11,2)+low
    variants=[grid,grid[::-1],grid[:,::-1],grid[::-1,::-1]]
    found=min(variants,key=lambda x:np.linalg.norm(x.reshape(-1,2)-expected))
    error=np.linalg.norm(found.reshape(-1,2)-expected,axis=1)
    return {'detected':True,'count':88,'rms_px':float(np.sqrt(np.mean(error**2))),
            'max_px':float(error.max()),'corners_px':found.reshape(-1,2).tolist(),
            'roi_xyxy':np.r_[low,high].tolist()}
