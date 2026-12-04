"""Calibration task's initial board-relative placement; no device or controller.

Nominal mounts bootstrap coarse placement only. These estimates never enter the
calibration observations or replace the independently fitted board poses.
"""
from dataclasses import dataclass
from itertools import product
from typing import Callable
import time
import cv2
import numpy as np
from scipy.spatial.transform import Rotation
from eno_localization.sources import planar_board
from eno_localization.sources.planar_board import PlanarBoardPoseRejected
from .geometry import camera_order, make_transform


DEFAULT_MAX_REPROJECTION_ERROR_PX = 1.0
SAME_POSE_TRANSLATION_M = .001
SAME_POSE_ROTATION_RAD = np.deg2rad(.1)


def _transform_difference(a, b):
    translation = float(np.linalg.norm(a[:3, 3] - b[:3, 3]))
    rotation = float(Rotation.from_matrix(a[:3, :3].T @ b[:3, :3]).magnitude())
    return translation, rotation


def _refined_board_candidates(sample, K):
    points = np.asarray(sample['object_points'], dtype=np.float64)
    pixels = np.asarray(sample['pixels'], dtype=np.float64)
    for _, seed in planar_board.pose_candidates(sample, K):
        if not np.isfinite(seed).all():
            continue
        # IPPE supplies the planar pose seeds, which can be biased near a frontal view.
        rvec = cv2.Rodrigues(seed[:3, :3])[0]
        tvec = seed[:3, 3:4].copy()
        try:
            rvec, tvec = cv2.solvePnPRefineLM(points, pixels, K, None, rvec, tvec)
        except cv2.error:
            continue
        rotation = cv2.Rodrigues(rvec)[0]
        translation = tvec.ravel()
        if (not np.isfinite(rotation).all() or not np.isfinite(translation).all()
                or np.min((points @ rotation.T + translation)[:, 2]) <= 0
                or rotation[:, 2] @ translation >= 0):
            continue
        projected = cv2.projectPoints(points, rvec, tvec, K, None)[0].reshape(-1, 2)
        rms = float(np.sqrt(np.mean(np.sum((projected - pixels) ** 2, axis=1))))
        if np.isfinite(rms):
            yield rms, make_transform(rotation, translation)


def _camera_board_candidates(sample, K, max_reprojection_error_px):
    refined = sorted(_refined_board_candidates(sample, K), key=lambda candidate: candidate[0])
    candidates = []
    for rms, pose in refined:
        if rms > max_reprojection_error_px:
            break
        # Both IPPE seeds can converge to the same pose after refinement.
        differences = (_transform_difference(pose, known) for _, known in candidates)
        if not any(t <= SAME_POSE_TRANSLATION_M and r <= SAME_POSE_ROTATION_RAD for t, r in differences):
            candidates.append((rms, pose))
    if not candidates:
        raise PlanarBoardPoseRejected('Chassis board pose rejected')
    if len(candidates) > 1 and candidates[1][0] - candidates[0][0] < .05:
        raise PlanarBoardPoseRejected('Chassis board pose ambiguous')
    return candidates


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
        candidates=[]
        rejected=[]
        for name in self.names:
            sample=record['cameras'].get(name,{})
            if not sample.get('accepted'):
                rejected.append(f'{name} 未检测到完整棋盘')
                continue
            try:
                poses = _camera_board_candidates(sample, self.K, self.max_reprojection_error_px)
                candidates.append([(rms, self.mounts[name] @ T) for rms, T in poses])
            except PlanarBoardPoseRejected as exc:
                rejected.append(f'{name} {exc}')
        if rejected:
            raise PlanarBoardPoseRejected('。'.join(rejected))
        cfg=self.config
        def difference(i, j):
            return _transform_difference(candidates[0][i][1], candidates[1][j][1])

        def consistent(delta):
            return (delta[0] <= cfg['pair_translation_tolerance_m']
                    and delta[1] <= cfg['pair_rotation_tolerance_rad'])

        selected = (0, 0)
        delta = difference(*selected)
        self.diagnostics['primary_stereo_difference'] = dict(translation_m=delta[0], rotation_rad=delta[1])
        if not consistent(delta):
            # A planar target may have two plausible poses in each image. Only
            # fall back when the stereo constraints identify a unique pairing.
            pairs = [(i, j) for i, j in product(*(range(len(v)) for v in candidates))
                     if consistent(difference(i, j))]
            if len(pairs) != 1:
                raise PlanarBoardPoseRejected('底盘双目板位姿不一致' if not pairs else '底盘双目标定板备选解不唯一')
            selected = pairs[0]
            delta = difference(*selected)
        translation, rotation = delta
        estimates = [v[i][1] for v, i in zip(candidates, selected)]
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
                           selected_pnp_indices=dict(zip(self.names, selected)),
                           selected_pnp_rms_px={name: v[i][0] for name, v, i in zip(self.names, candidates, selected)},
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
