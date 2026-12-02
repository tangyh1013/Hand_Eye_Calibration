"""MEI inverse projection and cubemap lookup; no robot or control imports."""
import json
import math
from pathlib import Path
import cv2
import numpy as np

# Optical coordinates: X right, Y down, Z forward. (forward, right, down).
FACES = [((0,0,1),(1,0,0),(0,1,0)), ((1,0,0),(0,0,-1),(0,1,0)),
         ((-1,0,0),(0,0,1),(0,1,0)), ((0,1,0),(1,0,0),(0,0,-1)),
         ((0,-1,0),(1,0,0),(0,0,1)), ((0,0,-1),(-1,0,0),(0,1,0))]


def validate_camera_pose(pose):
    R=np.asarray(pose['rotation'],dtype=float);t=np.asarray(pose['position_m'],dtype=float)
    if (R.shape!=(3,3) or t.shape!=(3,) or not np.isfinite(R).all() or not np.isfinite(t).all()
            or not np.allclose(R.T@R,np.eye(3),atol=1e-9,rtol=0)
            or not np.isclose(np.linalg.det(R),1,atol=1e-9,rtol=0)):
        raise ValueError('Invalid camera transform')


def localization_extrinsics(cfg):
    """Estimator mounts only. Rendering always uses cameras.parent_from_optical."""
    if 'localization_extrinsics' not in cfg:
        return {name:c['parent_from_optical'] for name,c in cfg['cameras'].items()}, {
            'id':'nominal_mounts', 'simulation_only':cfg.get('simulation_only',False),
            'hardware_validated':False}
    calibration=cfg['localization_extrinsics']
    if (not isinstance(calibration,dict) or calibration.get('schema_version')!=1
            or calibration.get('parent_body')!=cfg['parent_body']
            or set(calibration.get('cameras',{}))!=set(cfg['cameras'])
            or not isinstance(calibration.get('id'),str) or not calibration['id']
            or type(calibration.get('simulation_only')) is not bool
            or type(calibration.get('hardware_validated')) is not bool):
        raise ValueError('Invalid localization extrinsics calibration')
    if calibration['simulation_only'] and (cfg.get('simulation_only') is not True or calibration['hardware_validated']):
        raise ValueError('Simulation calibration cannot be used as hardware calibration')
    for pose in calibration['cameras'].values():
        validate_camera_pose(pose)
    metadata={key:calibration[key] for key in ('id','simulation_only','hardware_validated')}
    metadata['source']=calibration.get('source',{})
    return calibration['cameras'],metadata


def load_config(path):
    cfg=json.loads(Path(path).read_text())
    if cfg.get('schema_version')!=1 or cfg.get('model')!='mei':raise ValueError('Expected MEI camera config v1')
    for key in ('width','height','render_face_size','calibration_width','calibration_height'):
        if type(cfg[key]) is not int or not 16<=cfg[key]<=4096:raise ValueError('Invalid '+key)
    if not 0<float(cfg['fps'])<=60 or not 1<=cfg['jpeg_quality']<=100:raise ValueError('Invalid camera rate/quality')
    if not 0<cfg['near_m']<cfg['far_m']:raise ValueError('Invalid camera clipping range')
    if set(cfg['cameras'])!={'chassis_left','chassis_right'}:raise ValueError('Expected chassis_left/right')
    for camera in cfg['cameras'].values():
        k=camera['intrinsics'];values=np.array([k[x] for x in ('fx','fy','cx','cy','xi','k1','k2','p1','p2')])
        if not np.isfinite(values).all() or min(k['fx'],k['fy'])<=0:raise ValueError('Invalid MEI intrinsics')
        validate_camera_pose(camera['parent_from_optical'])
    left=np.array(cfg['cameras']['chassis_left']['parent_from_optical']['position_m'])
    right=np.array(cfg['cameras']['chassis_right']['parent_from_optical']['position_m'])
    if not np.isclose(np.linalg.norm(left-right),cfg['baseline_m'],atol=1e-8):raise ValueError('Baseline differs from extrinsics')
    localization_extrinsics(cfg)  # Reject malformed overrides before starting any process.
    tag = cfg.get('apriltag', {})
    if tag.get('enabled'):
        import importlib.util
        if not hasattr(cv2, 'aruco') or importlib.util.find_spec('scipy') is None:
            raise ValueError('AprilTag needs cv2.aruco and scipy in SDK_PYTHON')
        if tag.get('family') != 'tag36h11' or type(tag.get('id')) is not int or not 0 <= tag['id'] < 587:
            raise ValueError('Invalid AprilTag family/id')
        for key in ('size_m','white_border_m','surface_offset_m','height_m','rectified_fx','max_reprojection_error_px','stale_after_s'):
            if not np.isfinite(tag[key]) or tag[key] <= 0: raise ValueError('Invalid AprilTag '+key)
        for key in ('rectified_width','rectified_height'):
            if type(tag[key]) is not int or not 16 <= tag[key] <= 4096: raise ValueError('Invalid '+key)
        markers = tag.get('markers',[{'id':tag['id'],'board_position_m':[0,0,0]}])
        ids = [m['id'] for m in markers]
        if not markers or len(ids) != len(set(ids)): raise ValueError('Empty board or duplicate tag ID')
        for marker in markers:
            offset = np.asarray(marker['board_position_m'])
            if type(marker['id']) is not int or not 0 <= marker['id'] < 587 or offset.shape != (3,) or not np.isfinite(offset).all() or offset[2] != 0:
                raise ValueError('Invalid coplanar tag board layout')
        if tag.get('align_odometry'):
            for key in ('max_update_translation_m','max_update_yaw_rad','rear_gap_m','base_reference_height_m'):
                if not np.isfinite(tag[key]) or tag[key] <= 0: raise ValueError('Invalid alignment '+key)
    quality = cfg.get('apriltag', {}).get('quality')
    if quality:
        for key in ('pixel_sigma_floor_px','max_xy_sigma_m','max_yaw_sigma_rad',
                    'consistency_translation_m','consistency_yaw_rad'):
            if not math.isfinite(quality[key]) or quality[key] <= 0:
                raise ValueError('Invalid visual quality parameter: '+key)
        precision = quality.get('docking_max_xy_sigma_m', quality['max_xy_sigma_m'])
        if not math.isfinite(precision) or not 0 < precision <= quality['max_xy_sigma_m']:
            raise ValueError('Invalid docking_max_xy_sigma_m')
        count = quality['confirmation_frames']
        if isinstance(count, bool) or not isinstance(count, int) or count < 2:
            raise ValueError('confirmation_frames must be an integer >=2')
    return cfg


def effective_intrinsics(cfg, intrinsics):
    k=dict(intrinsics)
    sx=cfg['width']/cfg['calibration_width'];sy=cfg['height']/cfg['calibration_height']
    k.update(fx=k['fx']*sx,fy=k['fy']*sy,cx=(k['cx']+.5)*sx-.5,cy=(k['cy']+.5)*sy-.5)
    return k


def unproject(pixels, k):
    K=np.array([[k['fx'],0,k['cx']],[0,k['fy'],k['cy']],[0,0,1]],dtype=np.float64)
    D=np.array([k[n] for n in ('k1','k2','p1','p2')])
    observed = np.asarray(pixels, dtype=np.float64).reshape(-1, 1, 2)
    criteria = (cv2.TERM_CRITERIA_COUNT | cv2.TERM_CRITERIA_EPS, 100, 1e-12)
    xy = cv2.undistortPoints(observed, K, D, criteria=criteria).reshape(-1, 2)
    r2=np.sum(xy*xy,axis=1);disc=1+(1-k['xi']**2)*r2
    valid=np.isfinite(xy).all(axis=1)&(disc>=0)
    lam=(k['xi']+np.sqrt(np.maximum(disc,0)))/(1+r2)
    rays=np.column_stack((xy*lam[:,None],lam-k['xi']))
    return rays,valid


class MeiCubemap:
    def __init__(self, cfg, intrinsics):
        self.height,self.width=cfg['height'],cfg['width'];size=cfg['render_face_size'];self.size=size
        u,v=np.meshgrid(np.arange(self.width),np.arange(self.height))
        rays,valid=unproject(np.column_stack((u.ravel(),v.ravel())),effective_intrinsics(cfg,intrinsics))
        forward=np.array([f[0] for f in FACES]);scores=rays@forward.T
        chosen=np.argmax(scores,axis=1);self.maps={}
        for i,(f,r,d) in enumerate(FACES):
            mask=(chosen==i)&valid
            if not mask.any():continue
            denom=rays@np.array(f);denom=np.where(mask,denom,1)
            mx=((rays@np.array(r))/denom*size/2+(size-1)/2).reshape(self.height,self.width).astype('float32')
            my=((rays@np.array(d))/denom*size/2+(size-1)/2).reshape(self.height,self.width).astype('float32')
            self.maps[i]=(mask.reshape(self.height,self.width),mx,my)
        self.valid_fraction=float(valid.mean())
        self.behind_axis_fraction=float((valid&(rays[:,2]<0)).mean())

    def render(self, get_face):
        # One atlas lookup per eye preserves the same face choices and interpolation.
        # Clamping within each face retains BORDER_REPLICATE at cubemap seams.
        if not hasattr(self, 'atlas_maps'):
            size = self.size
            mx = np.zeros((self.height,self.width,2),np.int16)
            my = np.zeros((self.height,self.width),np.uint16)
            valid = np.zeros((self.height,self.width),dtype=bool)
            for i,(mask,x,y) in self.maps.items():
                face_xy, fractions = cv2.convertMaps(np.clip(x,0,size-1),np.clip(y,0,size-1),cv2.CV_16SC2)
                face_xy[:,:,0] += (i%3)*size
                face_xy[:,:,1] += (i//3)*size
                mx[mask] = face_xy[mask]
                my[mask] = fractions[mask]
                valid |= mask
            self.atlas_maps = mx,my,valid
        size = self.size
        atlas = np.zeros((size*2,size*3,3),dtype=np.uint8)
        for i in self.maps:
            atlas[(i//3)*size:(i//3+1)*size,(i%3)*size:(i%3+1)*size] = get_face(i)
        mx,my,valid = self.atlas_maps
        result = cv2.remap(atlas,mx,my,cv2.INTER_LINEAR)
        result[~valid] = 0
        return result
