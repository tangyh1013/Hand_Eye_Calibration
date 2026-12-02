"""Calibration task's initial board-relative placement; no device or controller.

Nominal mounts bootstrap coarse placement only. These estimates never enter the
calibration observations or replace the independently fitted board poses.
"""
from dataclasses import dataclass
from typing import Callable
import time
import numpy as np
from scipy.spatial.transform import Rotation
from eno_localization.sources import planar_board
from eno_localization.sources.planar_board import PlanarBoardPoseRejected
from .geometry import camera_order


DEFAULT_MAX_REPROJECTION_ERROR_PX = 1.0


def _select_camera_from_board(sample, K, max_reprojection_error_px):
    candidates = planar_board.pose_candidates(sample, K)
    if (not candidates or not np.isfinite(candidates[0][0])
            or candidates[0][0] > max_reprojection_error_px):
        raise PlanarBoardPoseRejected('Chassis board pose rejected')
    if len(candidates) > 1 and candidates[1][0] - candidates[0][0] < .05:
        raise PlanarBoardPoseRejected('Chassis board pose ambiguous')
    return candidates[0][1]


def planar_transform(pose):
    x,y,yaw=np.asarray(pose,dtype=float)
    c,s=np.cos(yaw),np.sin(yaw)
    return np.array([[c,-s,0,x],[s,c,0,y],[0,0,1,0],[0,0,0,1.]])


def pose_difference(a,b):
    a,b=np.asarray(a),np.asarray(b)
    return float(np.linalg.norm(a[:2]-b[:2])),float(abs(np.arctan2(np.sin(a[2]-b[2]),np.cos(a[2]-b[2]))))


@dataclass(frozen=True)
class AlignmentPorts:
    # observe returns a stationary, exposure-bracketed (record, odometry_pose).
    observe: Callable[[float], tuple[dict, list[float]]]
    # move completes only after TaskManager success, cancellation ACK and measured stop.
    move: Callable[[np.ndarray, float], None]
    phase: Callable[[str], None]


class InitialAlignment:
    def __init__(self,nominal,K,group,station,config,*,clock=time.monotonic):
        if group not in ('front','rear'):raise ValueError('Unknown camera group')
        self.names=camera_order(nominal)[:2]
        self.mounts={n:np.asarray(nominal['cameras'][n],float) for n in self.names}
        self.K=np.asarray(K,float);self.group=group;self.station=dict(station);self.config=dict(config);self.clock=clock
        self.max_reprojection_error_px=config.get('max_reprojection_error_px',DEFAULT_MAX_REPROJECTION_ERROR_PX)
        if not np.isfinite(self.max_reprojection_error_px) or self.max_reprojection_error_px<=0:
            raise ValueError('Invalid initial alignment max_reprojection_error_px')
        self.diagnostics={'max_reprojection_error_px':self.max_reprojection_error_px}
        self.base_from_chassis=planar_transform(config['nominal_base_from_chassis_xyyaw'])
        for key in ('position_tolerance_m','yaw_tolerance_rad','pair_translation_tolerance_m',
                    'pair_rotation_tolerance_rad','max_board_tilt_rad','timeout_s'):
            if not np.isfinite(config[key]) or config[key]<=0:raise ValueError('Invalid initial alignment '+key)
        for key in ('stable_frames','max_moves'):
            if type(config[key]) is not int or config[key]<1:raise ValueError('Invalid initial alignment '+key)
        if (not np.isfinite(self.base_from_chassis).all() or self.K.shape!=(3,3) or not np.isfinite(self.K).all()
                or any(T.shape!=(4,4) or not np.isfinite(T).all() for T in self.mounts.values())):
            raise ValueError('Invalid nominal alignment geometry')
        if not np.isfinite([station[k] for k in ('distance_axis_m','lateral_m','yaw_offset_deg')]).all() or station['distance_axis_m']<=0:
            raise ValueError('Invalid first station')

    def estimate(self,record,pose):
        """Reuse the solver's fixed-camera PnP and nominal-mount initialization."""
        estimates=[]
        rejected=[]
        for name in self.names:
            sample=record['cameras'].get(name,{})
            if not sample.get('accepted'):
                rejected.append(f'{name} 未检测到完整棋盘')
                continue
            try:
                camera_from_board=_select_camera_from_board(sample,self.K,self.max_reprojection_error_px)
                estimates.append(self.mounts[name]@camera_from_board)
            except PlanarBoardPoseRejected as exc:
                rejected.append(f'{name} {exc}')
        if rejected:
            raise PlanarBoardPoseRejected('。'.join(rejected))
        a,b=estimates
        translation=float(np.linalg.norm(a[:3,3]-b[:3,3]))
        rotation=float(Rotation.from_matrix(a[:3,:3].T@b[:3,:3]).magnitude())
        cfg=self.config
        if translation>cfg['pair_translation_tolerance_m'] or rotation>cfg['pair_rotation_tolerance_rad']:
            raise PlanarBoardPoseRejected('底盘双目板位姿不一致')
        board=np.eye(4)
        board[:3,3]=np.median([T[:3,3] for T in estimates],axis=0)
        board[:3,:3]=Rotation.from_matrix([T[:3,:3] for T in estimates]).mean().as_matrix()
        board=planar_transform(pose)@self.base_from_chassis@board
        if board[2,1]<np.cos(cfg['max_board_tilt_rad']):
            raise PlanarBoardPoseRejected('标定板竖直方向或朝向不符合落地板约定')
        normal=board[:2,2];normal=normal/np.linalg.norm(normal)
        right=np.array([-normal[1],normal[0]])
        position=(board[:2,3]+normal*self.station['distance_axis_m']-right*self.station['lateral_m'])
        yaw=np.arctan2(-normal[1],-normal[0])+np.deg2rad(self.station['yaw_offset_deg'])+(np.pi if self.group=='rear' else 0)
        goal=planar_transform([*position,yaw])@np.linalg.inv(self.base_from_chassis)
        target=np.r_[goal[:2,3],np.arctan2(goal[1,0],goal[0,0])]
        return target,dict(pair_translation_m=translation,pair_rotation_rad=rotation,
                           max_reprojection_error_px=self.max_reprojection_error_px,
                           odom_from_board_nominal=board.tolist())

    def run(self,ports):
        cfg=self.config;deadline=self.clock()+cfg['timeout_s'];moves=[];rejections=0;last_reason='等待观测'
        def remaining():
            left=deadline-self.clock()
            if left<=0:raise TimeoutError('起点自动对齐超时：'+last_reason)
            return left
        while True:
            ports.phase('起点自动对齐：停稳观察标定板')
            previous=None;stable=0
            while stable<cfg['stable_frames']:
                record,pose=ports.observe(remaining())
                remaining()
                try:target,quality=self.estimate(record,pose)
                except PlanarBoardPoseRejected as exc:
                    rejections+=1;last_reason=str(exc);stable=0;previous=None
                    self.diagnostics.update(last_rejection=last_reason,rejected_observations=rejections,moves=moves)
                    ports.phase('起点自动对齐：'+last_reason)
                    continue
                same=previous is not None and all(e<=limit for e,limit in zip(pose_difference(target,previous),
                    (cfg['position_tolerance_m'],cfg['yaw_tolerance_rad'])))
                stable=stable+1 if same else 1;previous=target
            error=pose_difference(target,pose)
            self.diagnostics.update(pose=list(pose),target=target.tolist(),position_error_m=error[0],yaw_error_rad=error[1],moves=moves,rejected_observations=rejections,quality=quality)
            if error[0]<=cfg['position_tolerance_m'] and error[1]<=cfg['yaw_tolerance_rad']:
                ports.phase('起点自动对齐完成，进入采样计划')
                return dict(aligned=True,reference='nominal_mounts_not_calibration_truth',
                            pose=list(pose),target=target.tolist(),position_error_m=error[0],yaw_error_rad=error[1],
                            moves=moves,rejected_observations=rejections,quality=quality)
            if len(moves)>=cfg['max_moves']:raise RuntimeError('起点自动对齐复核未通过，未开始正式采样')
            ports.phase('起点自动对齐：MoveToPose就位')
            ports.move(target,remaining())
            moves.append(dict(target=target.tolist(),before_position_error_m=error[0],before_yaw_error_rad=error[1]))
