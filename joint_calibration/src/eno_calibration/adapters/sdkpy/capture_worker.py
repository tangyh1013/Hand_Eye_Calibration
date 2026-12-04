"""Fixed-board capture at the planned stations. Solver never consumes odometry."""
from ...frame_contract import annotate
from ...initial_alignment import InitialAlignment, AlignmentPorts, PlanarBoardPoseRejected
import argparse
from contextlib import contextmanager
import gc
from itertools import groupby, pairwise
import json
import logging
from pathlib import Path
import signal
import time
import cv2
import numpy as np
from eno_sdkpy.cameras import SdkCameraGroup
from .exposure import independent_frame_config, lock_exposure
from .motion import MotionService,sdk_root,station_targets,wrap
from .process_signals import camera_cancellation
from .standstill import EXPOSURE_SETTLE_NS, PreviewFeedback
from .video_preview import VideoPreview
from .intrinsics import cache_file, resolve as resolve_intrinsics
from eno_sdkpy.clock import CameraClockBridge
from ...checkerboard import (MIN_CORNER_SPACING_P10_PX, MIN_INNER_CORNER_MARGIN_PX, detect,
                             grid_image_quality, native_corners, object_points)
from ...rectification import BoardPose
from ...preview import Publisher
from ...storage import write_json,save_images
from ...retention import observation
from ...live_preview import push


logger = logging.getLogger(__name__)
PREVIEW_STARTUP_TIMEOUT_S = 12
PREVIEW_OPEN_ATTEMPTS = 3
PREVIEW_STARTUP_BUNDLES = 3
PREVIEW_EXPOSURE_WARMUP_S = .5
FRAME_QUALITY_REASONS = {
    'board_too_small': '棋盘角点间距偏小',
    'corner_margin_too_small': '棋盘角点过于靠近画面边缘',
}
JOINT_TARGET_TOLERANCE_RAD = .009
MAX_WAIST_CORRECTION_ERROR_RAD = 2 * JOINT_TARGET_TOLERANCE_RAD
MIN_WAIST_CORRECTION_TIME_LEFT_S = 4.
STATION_ARRIVAL_TOLERANCE = (.004, np.deg2rad(.4))
POSE_CAPTURE_TIMEOUT_S = 30.
RESERVE_POSES_PER_STATION = 5


class PreviewStartupTimeout(TimeoutError):
    pass


class SampleCaptureTimeout(TimeoutError):
    """A pose ran out of time before all cameras captured a valid board view."""


def station_reserve_poses(rows):
    """Use midpoints along the last five original segments, in reverse order."""
    segments = list(pairwise(rows))[-RESERVE_POSES_PER_STATION:]
    return [
        dict(id=f'{rows[0]["id"]}_reserve{index:02d}', board_id=before['board_id'],
             return_via=after['id'], segment_start=before['id'],
             q_rad=((np.asarray(before['q_rad']) + after['q_rad']) / 2).tolist())
        for index, (before, after) in enumerate(reversed(segments), 1)
    ]


class Capture:
    def __init__(self,root,group,publish,dataset):
        self.root=root;self.group=group;self.dataset=dataset;dataset.mkdir()
        self.config=independent_frame_config(json.loads((root/'configs'/group/'hardware.json').read_text()))
        self.nominal=annotate(json.loads((root/'configs'/group/'nominal.json').read_text()))
        self.plan=json.loads((root/'configs'/group/'plan.json').read_text())
        self.reserve_plan = {
            station: station_reserve_poses(list(rows))
            for station, rows in groupby(self.plan, key=lambda row: row['board_id'])
        }
        write_json(dataset/'hardware.json',self.config);write_json(dataset/'plan.json',self.plan)
        write_json(dataset/'reserve_plan.json',self.reserve_plan)
        display=json.loads((root/'configs/web.json').read_text());display['guide_bounds_by_mount']={};display['guide_bounds_by_camera']={}
        display['separate_live_video']=True
        display['alignment_before_capture']=bool(self.config.get('initial_alignment',{}).get('enabled',False))
        self.video=None
        self.last_bundle_stamps=None
        self.exposure_fault=None
        self.locked_after_ns=None
        self.last_start_check=0.
        self.start_check_stage=None
        self.raw_images={}
        self.publisher=Publisher(publish,display,False);self.publish=publish
        self.rectify={n:BoardPose(c) for n,c in self.config['intrinsics'].items()}
        matrices = [self.rectify[n].K for n in self.config['camera_ids']]
        if not matrices or any(not np.allclose(k, matrices[0], rtol=0., atol=1e-9) for k in matrices[1:]):
            raise ValueError('Calibration solver requires identical rectified intrinsics for every camera')
        self.nominal['rectified_K'] = matrices[0].tolist()
        write_json(dataset/'nominal.json',self.nominal)
        self.bridge=CameraClockBridge();self.stop=False;self.last_logged=0
        self.observations=dict(complete=False,frames=[],skipped_attempts=[])
        self.persist()

    def prepare_intrinsics(self):
        self.config,evidence=resolve_intrinsics(self.config,cache_path=cache_file(self.group))
        self.rectify={n:BoardPose(c) for n,c in self.config['intrinsics'].items()}
        matrices=[self.rectify[n].K for n in self.config['camera_ids']]
        if any(not np.allclose(k,matrices[0],rtol=0.,atol=1e-9) for k in matrices[1:]):
            raise ValueError('Rectified camera matrices must match')
        self.nominal['rectified_K']=matrices[0].tolist()
        self.nominal['native_intrinsics'] = self.config['intrinsics']
        config = self.config.get('initial_alignment', {})
        if config.get('enabled', False):
            alignment = InitialAlignment(self.nominal, self.nominal['rectified_K'], self.group,
                                         self.plan[0]['station'], config)

            def check_start(record):
                try:
                    # A zero odometry pose suffices for the image geometry check.
                    _, quality = alignment.estimate(record, [0., 0., 0.])
                except PlanarBoardPoseRejected as exc:
                    return dict(passed=False, reason=str(exc))
                return dict(passed=True, translation_m=quality['pair_translation_m'],
                            rotation_rad=quality['pair_rotation_rad'])

            self.publisher.start_check = check_start
        write_json(self.dataset/'factory_intrinsics.json',evidence)
        write_json(self.dataset/'hardware.json',self.config)
        write_json(self.dataset/'nominal.json',self.nominal)

    def persist(self):write_json(self.dataset/'observations.json',self.observations)

    def check(self,motion,phase):
        if self.stop:raise InterruptedError('Calibration cancelled')
        motion.check()
        push(self.publish,'motion',dict(phase=phase,timestamp=time.monotonic()))

    def read_images(self,cameras):
        bundle=(self.video or cameras).read_bundle()
        if bundle is None:return None
        read_ns=time.monotonic_ns()
        sensor_stamps=bundle.metadata['sensor_timestamp_us']
        identity=tuple(sensor_stamps[name] for name in self.config['camera_ids'])
        if identity==self.last_bundle_stamps:return None
        self.last_bundle_stamps=identity
        # Pair after bundle acquisition/conversion, not before potentially slow I/O.
        # Reject this entire bundle on clock invalidity; the caller's existing
        # readiness/observation deadline still bounds recovery.
        try:
            self.bridge.sample()
            stamps={n:self.bridge.convert(sensor_stamps[n]) for n in self.config['camera_ids']}
        except ValueError as exc:
            now=time.monotonic_ns()
            self.exposure_fault=f'曝光时间戳无效（{exc}）'
            write_json(self.dataset/'camera_clock_rejection.json',dict(
                reason=str(exc),host_ns=now,generation=self.bridge.generation,
                pair_age_ns=None if self.bridge.paired_at is None else now-self.bridge.paired_at,
                exposure_age_ns={n:None if self.bridge.offset is None else
                    now-int(t)*1000-self.bridge.offset
                    for n,t in sensor_stamps.items()}))
            return None
        if self.locked_after_ns is not None and min(stamps.values())<=self.locked_after_ns:
            return None
        self.exposure_fault=None
        record=dict(id='live',cameras={},frame_read_timing=dict(
            exposure_to_read_ms={n:(read_ns-stamp)/1e6 for n,stamp in stamps.items()},
            exposure_span_ms=(max(stamps.values())-min(stamps.values()))/1e6))
        images={}
        self.raw_images=bundle.images
        for name in self.config['camera_ids']:
            raw=bundle.images[name];sensor_stamp=sensor_stamps[name]
            if raw.shape[1::-1]!=self.rectify[name].size:raise ValueError('Image dimensions differ from intrinsics')
            rect=cv2.remap(raw,*self.rectify[name].maps,cv2.INTER_LINEAR)
            points,details=detect(cv2.cvtColor(rect,cv2.COLOR_BGR2GRAY));images[name]=rect
            reason = details['reason']
            quality = None
            if points is not None and np.isfinite(points).all():
                quality = grid_image_quality(points, rect.shape)
                if quality['spacing_p10_px'] < MIN_CORNER_SPACING_P10_PX:
                    reason = 'board_too_small'
                elif quality['margin_px'] < MIN_INNER_CORNER_MARGIN_PX:
                    reason = 'corner_margin_too_small'
            accepted = quality is not None and reason == 'accepted'
            record['cameras'][name]=dict(accepted=accepted,reason=reason,corner_quality=quality,
                pixels=points.tolist() if accepted else [],object_points=object_points().tolist() if accepted else [],
                sensor_timestamp_us=int(sensor_stamp),exposure_monotonic_ns=stamps[name])
        if not self.publisher.preview or self.locked_after_ns is not None:
            self.publisher.publish(record,images,len(self.observations['frames']),len(self.plan))
        return record,images

    def wait(self,motion,_cameras,predicate,phase,timeout=90):
        end=None if timeout is None else time.monotonic()+timeout
        while end is None or time.monotonic()<end:
            self.check(motion,phase)
            if predicate():return
            # VideoPreview keeps streaming independently. Detect full-resolution
            # corners only when checking alignment or collecting a sample.
            time.sleep(.02)
        raise TimeoutError(phase+' timeout')

    def start_checks(self, feedback):
        window, motion_reason = feedback.stationary_status()
        locked = self.locked_after_ns is not None
        exposure_reason = '四路曝光和增益已锁定' if locked else '正在读取各路曝光和增益，等待手动锁定'
        return dict(standstill=dict(passed=window is not None, reason=motion_reason),
                    exposure=dict(passed=locked, reason=exposure_reason))

    def publish_start_checks(self, feedback):
        stage=self.start_check_stage
        now=time.monotonic()
        if stage is None or self.stop or now-self.last_start_check<.2:
            return
        self.last_start_check=now
        push(self.publish, 'start_checks', dict(timestamp=now, stage=stage, checks=self.start_checks(feedback)))

    def wait_for_start(self, cameras, start_file):
        self.publisher.preview=True
        opened_at=last_frame=time.monotonic()
        bundles=0
        while not self.stop:
            if self.locked_after_ns is not None:
                try:
                    request_text=start_file.read_text()
                except FileNotFoundError:
                    pass
                else:
                    after=json.loads(request_text)['after_monotonic_ns']
                    if type(after) is not int or not 0<after<=time.monotonic_ns():
                        raise ValueError('正式采集的开始时间无效')
                    self.publisher.preview=False
                    return after
            if self.read_images(cameras) is not None:
                bundles+=1
                last_frame=time.monotonic()
                if (self.locked_after_ns is None and bundles>=PREVIEW_STARTUP_BUNDLES
                        and last_frame-opened_at>=PREVIEW_EXPOSURE_WARMUP_S):
                    self.locked_after_ns=self.lock_camera_exposure(cameras)
                    self.publisher.streak=0
                    last_frame=time.monotonic()
            idle=time.monotonic()-last_frame
            if self.locked_after_ns is None and idle>PREVIEW_STARTUP_TIMEOUT_S:
                raise PreviewStartupTimeout(f'四路预览未就绪，本次启动收到 {bundles} 组完整画面')
            if idle>30:
                raise TimeoutError('预览连续 30 秒未收到新的四路有效画面')
            time.sleep(.02)
        raise InterruptedError('Calibration cancelled before motion')

    def lock_camera_exposure(self, cameras):
        push(self.publish, 'motion', dict(phase='锁定四路相机曝光和增益', timestamp=time.monotonic()))
        result = lock_exposure(cameras.group, self.config['camera_ids'], cancelled=lambda: self.stop)
        write_json(self.dataset/'camera_exposure.json', result)
        return result['verified_monotonic_ns']

    def confirm_board(self, cameras, after, feedback):
        self.start_check_stage='before_motion'
        push(self.publish,'motion',dict(phase='复核手动曝光、停稳和棋盘',timestamp=time.monotonic()))
        deadline=time.monotonic()+30
        stable=0
        last_stamps=None
        reason='等待各路相机提供手动锁定后的新画面'
        reported_reason=None
        while stable<3:
            if self.stop:
                raise InterruptedError('Calibration cancelled before motion')
            if time.monotonic()>deadline:
                raise TimeoutError(f'{reason}，未启动标定运动')
            data=self.read_images(cameras)
            stamps=()
            if data is not None:
                record=data[0]
                views=record['cameras']
                stamps=tuple(views[name]['exposure_monotonic_ns'] for name in self.config['camera_ids'])
            checks=self.start_checks(feedback)
            failed=next((item['reason'] for item in checks.values() if not item['passed']),None)
            if failed is not None:
                stable=0
                reason=failed
            elif stamps and min(stamps)>after and (last_stamps is None or all(
                    current>previous for current,previous in zip(stamps,last_stamps))):
                last_stamps=stamps
                if not all(camera['accepted'] for camera in views.values()):
                    stable=0
                    reason='锁定曝光后未连续确认四路完整棋盘'
                else:
                    geometry=self.publisher.start_check(record) if self.publisher.start_check is not None else None
                    if geometry is not None and not geometry['passed']:
                        stable=0
                        reason=geometry['reason']
                    else:
                        stable+=1
                        reason='等待连续三组满足条件的新画面'
            if reason!=reported_reason:
                push(self.publish, 'motion', dict(phase='启动运动前复核 · '+reason, timestamp=time.monotonic()))
                reported_reason=reason
            time.sleep(.02)

    @contextmanager
    def open_preview(self, start_file, cancel, feedback=None):
        def refresh_checks():
            if feedback is not None:
                self.publish_start_checks(feedback)

        for attempt in range(1,PREVIEW_OPEN_ATTEMPTS+1):
            if self.stop:
                raise InterruptedError('Calibration cancelled before motion')
            self.last_bundle_stamps=None
            self.exposure_fault=None
            self.locked_after_ns=None
            self.publisher.streak=0
            self.start_check_stage='preview'
            with SdkCameraGroup(self.config) as cameras, camera_cancellation(cancel), VideoPreview(
                    cameras,self.rectify,self.publish,on_tick=refresh_checks) as video:
                self.video=video
                try:
                    after=self.wait_for_start(cameras,start_file)
                except PreviewStartupTimeout as exc:
                    if self.stop or start_file.exists():
                        raise
                    if attempt==PREVIEW_OPEN_ATTEMPTS:
                        raise TimeoutError(f'相机已尝试开流 {attempt} 次，{exc}') from None
                    logger.warning('%s，正在重新打开相机（%d/%d）',exc,attempt+1,PREVIEW_OPEN_ATTEMPTS)
                else:
                    yield cameras,after
                    return
                finally:
                    self.start_check_stage=None
                    self.video=None

    def run(self, start_file):
        motion=None;gc_was_enabled=gc.isenabled()
        def cancel(*_):self.stop=True
        try:
            self.prepare_intrinsics()
            with PreviewFeedback(self.config['network_interface'], sdk_root()) as feedback, \
                    self.open_preview(start_file,cancel,feedback) as (cameras,after):
                self.confirm_board(cameras,max(after,self.locked_after_ns),feedback)
                if self.stop:
                    raise InterruptedError('Calibration cancelled before motion')
                self.start_check_stage=None
                feedback.request_stop();feedback.close()
                # Keep the same camera owner and open control only after fresh confirmation.
                import stark_telemetry as telemetry
                telemetry.configure_default(Path(telemetry.__file__).with_name('telemetry.toml'),
                                            output_parent=self.dataset/'telemetry')
                gc.collect();gc.disable()  # Same control policy as SdkApplication and physics_worker.
                checked_plan = [*self.plan, *(pose for reserves in self.reserve_plan.values() for pose in reserves)]
                motion=MotionService(self.dataset,self.nominal,checked_plan,
                                     interface=self.config['network_interface'],
                                     arrival_tolerance=STATION_ARRIVAL_TOLERANCE)
                with motion:
                    self.wait(motion,cameras,lambda:motion.check() is not None and motion.check()['pose'] is not None and motion.aligner.status()['ready'], '等待反馈与时钟稳定',15)
                    self.align_first_station(motion,cameras)
                    targets=station_targets(self.plan,motion.check()['pose'],self.group)
                    for index, (station, rows) in enumerate(groupby(self.plan, key=lambda row: row['board_id'])):
                        anchor = self.park_at_station(motion, cameras, targets[station], station, index > 0)
                        self.capture_station(motion, cameras, list(rows), self.reserve_plan[station], anchor)
            captured = {f.get('replaces_planned_id', f['id']) for f in self.observations['frames']}
            missing = [row['id'] for row in self.plan if row['id'] not in captured]
            self.observations.update(complete=not missing, missing_planned_ids=missing)
            self.persist()
        finally:
            if gc_was_enabled:gc.enable()
            write_json(self.dataset/'shutdown.json',dict(closed=motion is None or motion.closed,cancelled=self.stop))

    def park_at_station(self, motion, cameras, target, station, release):
        if release:
            self.wait(motion,cameras,motion.release_wheels,'站位切换前确认停稳',None)
            self.wait(motion,cameras,motion.wheels_released,'解除车轮驻车',None)
        self.wait(motion,cameras,lambda:motion.move_base(target),'启动站位移动',None)
        self.wait(motion,cameras,lambda:motion.base_arrived(target),f'底盘移动至站位 {station}')
        self.wait(motion,cameras,lambda:motion.stationary() is not None,'底盘到位后等待停稳',None)
        with motion.lock:
            motion.base_target = None
        stopped_at=time.monotonic()
        self.wait(motion,cameras,lambda:time.monotonic()-stopped_at>1.2 and motion.park_wheels(),'底盘停稳',None)
        self.wait(motion,cameras,motion.wheels_parked,'X形车轮驻车与停稳',None)
        return np.asarray(motion.check()['pose'])

    def move_waist(self, motion, cameras, row):
        self.check(motion, '准备采样 '+row['id'])
        duration = motion.move_joints(row['q_rad'])
        started = time.monotonic()
        self.wait(motion,cameras,lambda:time.monotonic()-started>=duration,'腰部运动 '+row['id'],duration+30)

    def confirm_waist_hold(self, motion, cameras, phase):
        # The next trajectory starts from measured joint positions.
        self.wait(motion, cameras, lambda: motion.stationary() is not None, phase, 10)

    def attempt_pose(self, motion, cameras, row, anchor):
        self.move_waist(motion, cameras, row)
        try:
            self.capture_one(motion,cameras,row,anchor)
        except SampleCaptureTimeout as exc:
            feedback = motion.check()
            measured = np.asarray(feedback['position'])
            target = np.asarray(row['q_rad'])
            error = measured - target
            self.observations['skipped_attempts'].append(dict(
                pose_id=row['id'], planned_id=row.get('replaces_planned_id', row['id']),
                station_id=row['board_id'], error=str(exc),
                q_target_rad=target.tolist(), q_measured_rad=measured.tolist(),
                joint_error_rad=error.tolist(), max_joint_error_rad=float(np.max(np.abs(error))),
            ))
            self.persist()
            # A sampling timeout is recoverable only with fresh feedback and
            # confirmed standstill before issuing another trajectory.
            self.confirm_waist_hold(motion, cameras, '跳过超时姿态前确认停稳')
            return False
        return True

    def capture_station(self, motion, cameras, rows, reserves, anchor):
        missing = [row for row in rows if not self.attempt_pose(motion,cameras,row,anchor)]
        waypoints = {row['id']: row for row in rows}
        for index, reserve in enumerate(reserves):
            if not missing:
                break
            if index:
                # Follow the original waypoints in reverse, waiting for
                # measured standstill at each transition.
                waypoint = waypoints[reserve['return_via']]
                self.move_waist(motion, cameras, waypoint)
                self.confirm_waist_hold(motion, cameras, '备用过渡点停稳')
            original = missing[0]
            replacement = dict(original, id=reserve['id'], q_rad=reserve['q_rad'],
                               replaces_planned_id=original['id'])
            if self.attempt_pose(motion,cameras,replacement,anchor):
                missing.pop(0)

    def align_first_station(self,motion,cameras):
        config=self.config.get('initial_alignment',{})
        if not config.get('enabled',False):return
        algorithm=InitialAlignment(self.nominal,self.nominal['rectified_K'],self.group,
            self.plan[0]['station'],config)
        last_exposure={}
        phase='起点自动对齐'
        def report(value):
            nonlocal phase
            phase=value;self.check(motion,phase)
        def observe(timeout):
            deadline=time.monotonic()+timeout
            rejection='等待新的相机画面和停稳反馈'
            counts=algorithm.diagnostics.setdefault('observation_rejections',{})

            def reject(check, reason):
                nonlocal rejection
                rejection=reason
                counts[check]=counts.get(check,0)+1
                algorithm.diagnostics['last_observation_rejection']=dict(check=check,reason=reason)
                time.sleep(.02)

            while time.monotonic()<deadline:
                self.check(motion,phase+' · '+rejection)
                stable,reason=motion.stationary_status()
                if stable is None:
                    reject('standstill',reason)
                    continue
                data=self.read_images(cameras)
                if data is None:
                    reject('exposure',self.exposure_fault or '等待各路相机提供新画面')
                    continue
                record,_=data
                # Exposure must fall within continuously measured standstill;
                # a late detector result cannot refresh the acquisition time.
                after,reason=motion.stationary_status(since_ns=stable[0])
                if after is None:
                    reject('standstill_after_detection',reason)
                    continue
                stamps={n:record['cameras'][n]['exposure_monotonic_ns'] for n in algorithm.names}
                if min(stamps.values())<stable[0]+EXPOSURE_SETTLE_NS or max(stamps.values())>after[1]:
                    reject('exposure_window','曝光时刻未落在实测停稳窗口内')
                    continue
                if any(stamp<=last_exposure.get(name,0) for name,stamp in stamps.items()):
                    reject('reused_exposure','等待各路相机的新曝光')
                    continue
                last_exposure.update(stamps)
                return record,list(motion.check()['pose'])
            raise TimeoutError(f'起点自动对齐：没有停稳曝光中的有效新观测（{rejection}）')
        def move(target,timeout):
            end=time.monotonic()+timeout
            def remaining():
                left=end-time.monotonic()
                if left<=0:raise TimeoutError('起点自动对齐：MoveToPose超时')
                return left
            try:
                self.wait(motion,cameras,lambda:motion.move_base(target),'起点自动对齐：启动MoveToPose',remaining())
                self.wait(motion,cameras,lambda:motion.base_arrived(target),'起点自动对齐：驶向计划首站',remaining())
            finally:
                with motion.lock:motion.base_target=None
            self.wait(motion,cameras,lambda:motion.stationary() is not None and motion.check().get('move_idle',False),
                      '起点自动对齐：取消完成并确认停稳',remaining())
        try:
            result=algorithm.run(AlignmentPorts(observe,move,report))
            write_json(self.dataset/'initial_alignment.json',dict(algorithm.diagnostics,**result))
        except BaseException as exc:
            write_json(self.dataset/'initial_alignment.json',dict(algorithm.diagnostics,aligned=False,error=repr(exc)))
            raise

    def correct_waist_target(self, motion, row, target, error):
        delta = np.clip(error, -JOINT_TARGET_TOLERANCE_RAD, JOINT_TARGET_TOLERANCE_RAD)
        command = target - np.where(np.abs(error) >= JOINT_TARGET_TOLERANCE_RAD, delta, 0.)
        try:
            motion.validate_q(command)
        except ValueError:
            return None
        self.check(motion, '小幅修正腰部位置 '+row['id'])
        duration = motion.move_joints(command)
        end_ns = time.monotonic_ns() + round(duration*1e9)
        self.observations.setdefault('waist_corrections', []).append(dict(
            pose_id=row['id'], q_target_rad=target.tolist(), joint_error_rad=error.tolist(),
            q_command_rad=command.tolist(), trajectory_end_monotonic_ns=end_ns,
        ))
        return end_ns

    def capture_one(self,motion,cameras,row,anchor):
        frames = self.observations['frames']
        previous = frames[-1] if frames else None
        reference = next((f for f in frames if f['board_id'] == row['board_id']), None)
        end=time.monotonic()+POSE_CAPTURE_TIMEOUT_S
        target = np.asarray(row['q_rad'])
        last_rejection = '等待各路相机的新画面'
        drift_recorded = False
        correction_checked = False
        correction_end_ns = None
        while time.monotonic()<end:
            self.check(motion,'停稳采集 '+row['id'])
            r=motion.check();p=np.asarray(r['pose'])
            translation=float(np.linalg.norm(p[:2]-anchor[:2]));yaw=float(abs(wrap(p[2]-anchor[2])))
            if not drift_recorded and (translation>.002 or yaw>.002):
                write_json(self.dataset/'station_drift.json',dict(sample_id=row['id'],
                    anchor=np.asarray(anchor).tolist(),pose=p.tolist(),host_ns=r.get('host_ns'),
                    translation_m=translation,yaw_rad=yaw,translation_limit_m=.002,yaw_limit_rad=.002,
                    translation_exceeded=translation>.002,yaw_exceeded=yaw>.002,enforced=False))
                # Record-only: station drift no longer rejects or stops capture.
                drift_recorded = True
            stable=motion.stationary()
            if stable is None or (correction_end_ns is not None and stable[0] < correction_end_ns):
                last_rejection = '等待实测停稳'
                time.sleep(.02)
                continue
            error = np.asarray(r['position']) - target
            max_error = np.max(np.abs(error))
            if max_error >= JOINT_TARGET_TOLERANCE_RAD:
                last_rejection = '腰部实测位置未进入目标容差'
                if (not correction_checked and max_error < MAX_WAIST_CORRECTION_ERROR_RAD
                        and end-time.monotonic() >= MIN_WAIST_CORRECTION_TIME_LEFT_S):
                    correction_checked = True
                    correction_end_ns = self.correct_waist_target(motion, row, target, error)
                time.sleep(.02)
                continue
            data=self.read_images(cameras)
            if data is None:time.sleep(.02);continue
            record,images=data
            views = record['cameras']
            rejected = [f"{name} {FRAME_QUALITY_REASONS.get(view.get('reason'), '未检测到完整棋盘')}"
                        for name, view in views.items() if not view['accepted']]
            if rejected:
                last_rejection = '、'.join(rejected)
                continue
            exposures = {name: view['exposure_monotonic_ns'] for name, view in views.items()}
            # The same sensor frame may get a slightly different host time
            # when the clock bridge samples a fresh offset.
            if previous and any(view['sensor_timestamp_us'] <= previous['cameras'][name]['sensor_timestamp_us']
                                for name, view in views.items()):
                last_rejection = '本组包含上一姿态已使用的曝光'
                continue
            # Require measured stationarity to cover every exposure, including detection time.
            after=motion.stationary(seconds=max(1.,(time.monotonic_ns()-stable[0])/1e9))
            if after is None:
                last_rejection = '曝光和角点检测未被同一段停稳窗口覆盖'
                continue
            qs=[];valid=True
            for camera in record['cameras'].values():
                t=camera['exposure_monotonic_ns']
                if not stable[0]+200_000_000<=t<=after[1]:valid=False;break
                try:q,status=motion.aligner.at_exposure(t,stationary=True)
                except ValueError:valid=False;break
                qs.append(q);camera.update(q_rad=list(q),joint_clock=status)
            if not valid:
                last_rejection = '曝光时刻未落在停稳窗口内或缺少对应的关节反馈'
                continue
            joint_span = np.ptp(np.asarray(qs), axis=0)
            if np.max(joint_span) > .0005:
                last_rejection = '四路曝光对应的实测关节角不一致'
                continue
            exposure_target_error = float(np.max(np.abs(np.asarray(qs) - target)))
            if exposure_target_error >= JOINT_TARGET_TOLERANCE_RAD:
                last_rejection = '曝光时的实测关节角超出目标容差'
                continue
            if time.monotonic() >= end:
                last_rejection = '在采样截止后才完成角点检查'
                break
            record.update(id=row['id'],board_id=row['board_id'],split=row['split'],q_rad=np.mean(qs,axis=0).tolist(),
                          stationary_window_ns=list(after),station_odometry_diagnostic=r['pose'])
            if 'replaces_planned_id' in row:
                record['replaces_planned_id'] = row['replaces_planned_id']
            if reference is None:
                reference = record
            drift = {}
            for name, view in views.items():
                if self.nominal['camera_chain_depths'][name] == 0:
                    delta = np.asarray(view['pixels']) - np.asarray(reference['cameras'][name]['pixels'])
                    drift[name] = dict(rms_px=float(np.sqrt(np.mean(np.sum(delta**2, axis=1)))),
                                       mean_xy_px=delta.mean(axis=0).tolist())
            record['capture_quality'] = dict(
                exposure_skew_ms=(max(exposures.values())-min(exposures.values()))/1e6,
                joint_span_rad=joint_span.tolist(), max_joint_target_error_rad=exposure_target_error,
                station_reference_id=reference['id'],
                chassis_corner_drift=drift,
            )
            if 'frame_read_timing' in record:
                record['capture_quality']['exposure_to_read_ms'] = record['frame_read_timing']['exposure_to_read_ms']
            for name, intrinsics in self.nominal.get('native_intrinsics', {}).items():
                view = views[name]
                rectifier = self.rectify[name]
                native = native_corners(self.raw_images[name], np.asarray(view['pixels']),
                                        rectifier.K, intrinsics)
                if native is not None:
                    view['native_pixels'] = native.tolist()
            save_images(self.dataset,row['id'],images)
            save_images(self.dataset/'raw',row['id'],self.raw_images)
            record['source_domain']=motion.check()['source_domain']
            frames.append(observation(record));self.persist()
            self.publisher.publish(record,images,len(self.observations['frames']),len(self.plan));return
        raise SampleCaptureTimeout(f'No complete stationary board sample: {row["id"]}（{last_rejection}）')


def main():
    p=argparse.ArgumentParser();p.add_argument('--root',type=Path,required=True);p.add_argument('--group',required=True,choices=['front','rear']);p.add_argument('--publish',type=Path,required=True);p.add_argument('--dataset',type=Path,required=True)
    p.add_argument('--start-file',type=Path,required=True)
    a=p.parse_args()
    # The camera and SDK control threads share this process. Avoid starting a
    # CPU-wide OpenCV worker pool for remap, detection and image persistence.
    cv2.setNumThreads(min(cv2.getNumThreads(), 4))
    capture=Capture(a.root,a.group,a.publish,a.dataset)
    def cancel(*_):capture.stop=True
    for sig in (signal.SIGTERM,signal.SIGINT):signal.signal(sig,cancel)
    try:
        capture.run(a.start_file)
    except Exception as exc:
        cause = exc
        while cause.__cause__ or (not cause.__suppress_context__ and cause.__context__):
            cause = cause.__cause__ or cause.__context__
        error = f'{type(exc).__name__}: {exc}'
        if cause is not exc:
            error = f'{type(cause).__name__}: {cause}。{error}'
        write_json(a.dataset/'error.json',dict(error=error))
        raise

if __name__=='__main__':main()
