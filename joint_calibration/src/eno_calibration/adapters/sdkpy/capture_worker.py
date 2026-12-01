"""Fixed-board capture at the planned stations. Solver never consumes odometry."""
from ...frame_contract import annotate
from ...initial_alignment import InitialAlignment, AlignmentPorts
import argparse
from contextlib import contextmanager
import gc
import json
import logging
from pathlib import Path
import signal
import time
import cv2
import numpy as np
from eno_sdkpy.cameras import SdkCameraGroup
from .motion import MotionService,station_targets,wrap
from .process_signals import camera_cancellation
from .video_preview import VideoPreview
from .intrinsics import cache_file, resolve as resolve_intrinsics
from eno_sdkpy.clock import CameraClockBridge
from ...checkerboard import detect,object_points
from ...rectification import BoardPose
from ...preview import Publisher
from ...storage import write_json,save_images
from ...retention import observation
from ...live_preview import push


logger = logging.getLogger(__name__)
PREVIEW_STARTUP_TIMEOUT_S = 12
PREVIEW_OPEN_ATTEMPTS = 3
PREVIEW_STARTUP_BUNDLES = 3


class PreviewStartupTimeout(TimeoutError):
    pass


class Capture:
    def __init__(self,root,group,publish,dataset):
        self.root=root;self.group=group;self.dataset=dataset;dataset.mkdir()
        self.config=json.loads((root/'configs'/group/'hardware.json').read_text())
        self.nominal=annotate(json.loads((root/'configs'/group/'nominal.json').read_text()))
        self.plan=json.loads((root/'configs'/group/'plan.json').read_text())
        write_json(dataset/'hardware.json',self.config);write_json(dataset/'plan.json',self.plan)
        display=json.loads((root/'configs/web.json').read_text());display['guide_bounds_by_mount']={};display['guide_bounds_by_camera']={}
        display['separate_live_video']=True
        display['alignment_before_capture']=bool(self.config.get('initial_alignment',{}).get('enabled',False))
        self.video=None
        self.last_bundle_stamps=None
        self.raw_images={}
        self.publisher=Publisher(publish,display,False);self.publish=publish
        self.rectify={n:BoardPose(c) for n,c in self.config['intrinsics'].items()}
        matrices = [self.rectify[n].K for n in self.config['camera_ids']]
        if not matrices or any(not np.allclose(k, matrices[0], rtol=0., atol=1e-9) for k in matrices[1:]):
            raise ValueError('Calibration solver requires identical rectified intrinsics for every camera')
        self.nominal['rectified_K'] = matrices[0].tolist()
        write_json(dataset/'nominal.json',self.nominal)
        self.bridge=CameraClockBridge();self.stop=False;self.last_preview=0.;self.last_logged=0
        self.observations=dict(complete=False,frames=[])
        self.persist()

    def prepare_intrinsics(self):
        self.config,evidence=resolve_intrinsics(self.config,cache_path=cache_file(self.group))
        self.rectify={n:BoardPose(c) for n,c in self.config['intrinsics'].items()}
        matrices=[self.rectify[n].K for n in self.config['camera_ids']]
        if any(not np.allclose(k,matrices[0],rtol=0.,atol=1e-9) for k in matrices[1:]):
            raise ValueError('Rectified camera matrices must match')
        self.nominal['rectified_K']=matrices[0].tolist()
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
            write_json(self.dataset/'camera_clock_rejection.json',dict(
                reason=str(exc),host_ns=now,generation=self.bridge.generation,
                pair_age_ns=None if self.bridge.paired_at is None else now-self.bridge.paired_at,
                exposure_age_ns={n:None if self.bridge.offset is None else
                    now-int(t)*1000-self.bridge.offset
                    for n,t in sensor_stamps.items()}))
            return None
        record=dict(id='live',cameras={});images={}
        self.raw_images=bundle.images
        for name in self.config['camera_ids']:
            raw=bundle.images[name];sensor_stamp=sensor_stamps[name]
            if raw.shape[1::-1]!=self.rectify[name].size:raise ValueError('Image dimensions differ from intrinsics')
            rect=cv2.remap(raw,*self.rectify[name].maps,cv2.INTER_LINEAR)
            points,details=detect(cv2.cvtColor(rect,cv2.COLOR_BGR2GRAY));images[name]=rect
            record['cameras'][name]=dict(accepted=points is not None,reason=details['reason'],
                pixels=[] if points is None else points.tolist(),object_points=[] if points is None else object_points().tolist(),
                sensor_timestamp_us=int(sensor_stamp),exposure_monotonic_ns=stamps[name])
        self.publisher.publish(record,images,len(self.observations['frames']),len(self.plan))
        return record,images

    def wait(self,motion,cameras,predicate,phase,timeout=90):
        end=None if timeout is None else time.monotonic()+timeout
        while end is None or time.monotonic()<end:
            self.check(motion,phase)
            if predicate():return
            if time.monotonic()-self.last_preview>1:
                self.read_images(cameras);self.last_preview=time.monotonic()
            time.sleep(.02)
        raise TimeoutError(phase+' timeout')

    def wait_for_start(self, cameras, start_file):
        self.publisher.preview=True
        last_frame=time.monotonic()
        bundles=0
        while not self.stop:
            try:
                request_text=start_file.read_text()
            except FileNotFoundError:
                request_text=None
            if request_text is None:
                if self.read_images(cameras) is not None:
                    bundles+=1
                    last_frame=time.monotonic()
                idle=time.monotonic()-last_frame
                if bundles<PREVIEW_STARTUP_BUNDLES:
                    if idle>PREVIEW_STARTUP_TIMEOUT_S:
                        limit=self.config['max_camera_skew_us']/1000
                        raise PreviewStartupTimeout(f'四路同步预览未就绪，本次启动仅收到 {bundles} 组有效画面'
                                                    f'（曝光时间差上限 {limit:g} ms）')
                elif idle>30:
                    raise TimeoutError('预览连续 30 秒未收到新的四路有效同步画面')
                time.sleep(.02)
                continue
            after=json.loads(request_text)['after_monotonic_ns']
            if type(after) is not int or not 0<after<=time.monotonic_ns():
                raise ValueError('正式采集的开始时间无效')
            self.publisher.preview=False
            return after
        raise InterruptedError('Calibration cancelled before motion')

    def confirm_board(self, cameras, after):
        push(self.publish,'motion',dict(phase='确认开始后的四路同步新画面',timestamp=time.monotonic()))
        deadline=time.monotonic()+30
        stable=0
        last_stamps=None
        while stable<3:
            if self.stop:
                raise InterruptedError('Calibration cancelled before motion')
            if time.monotonic()>deadline:
                reason='未收到开始后的四路同步新画面' if last_stamps is None else '未连续确认四路完整棋盘'
                raise TimeoutError(f'{reason}，未启动标定运动')
            data=self.read_images(cameras)
            if data is not None:
                views=data[0]['cameras']
                stamps=tuple(views[name]['exposure_monotonic_ns'] for name in self.config['camera_ids'])
                fresh=min(stamps)>after and (last_stamps is None or all(
                    current>previous for current,previous in zip(stamps,last_stamps)))
                if fresh:
                    last_stamps=stamps
                    stable=stable+1 if all(camera['accepted'] for camera in views.values()) else 0
            time.sleep(.02)

    @contextmanager
    def open_preview(self, start_file, cancel):
        for attempt in range(1,PREVIEW_OPEN_ATTEMPTS+1):
            if self.stop:
                raise InterruptedError('Calibration cancelled before motion')
            self.last_bundle_stamps=None
            self.publisher.streak=0
            with SdkCameraGroup(self.config) as cameras, camera_cancellation(cancel), VideoPreview(
                    cameras,self.rectify,self.publish) as video:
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
                    self.video=None

    def run(self, start_file):
        motion=None;gc_was_enabled=gc.isenabled()
        def cancel(*_):self.stop=True
        try:
            self.prepare_intrinsics()
            with self.open_preview(start_file,cancel) as (cameras,after):
                self.confirm_board(cameras,after)
                if self.stop:
                    raise InterruptedError('Calibration cancelled before motion')
                # Keep the same camera owner and open control only after fresh confirmation.
                import stark_telemetry as telemetry
                telemetry.configure_default(Path(telemetry.__file__).with_name('telemetry.toml'),
                                            output_parent=self.dataset/'telemetry')
                gc.collect();gc.disable()  # Same control policy as SdkApplication and physics_worker.
                motion=MotionService(self.dataset,self.nominal,self.plan,interface=self.config['network_interface'])
                with motion:
                    self.wait(motion,cameras,lambda:motion.check() is not None and motion.check()['pose'] is not None and motion.aligner.status()['ready'], '等待反馈与时钟稳定',15)
                    self.align_first_station(motion,cameras)
                    targets=station_targets(self.plan,motion.check()['pose'],self.group)
                    station=None;anchor=None
                    for row in self.plan:
                        self.check(motion,'准备采样 '+row['id'])
                        if row['board_id']!=station:
                            if station is not None:
                                self.wait(motion,cameras,motion.release_wheels,'站位切换前确认停稳',None)
                                self.wait(motion,cameras,motion.wheels_released,'解除车轮驻车',None)
                            target=targets[row['board_id']]
                            self.wait(motion,cameras,lambda:motion.move_base(target),'启动站位移动',None)
                            def arrived():return motion.base_arrived(target)
                            self.wait(motion,cameras,arrived,'底盘移动至站位 '+str(row['board_id']))
                            self.wait(motion,cameras,lambda:motion.stationary() is not None,'底盘到位后等待停稳',None)
                            with motion.lock:motion.base_target=None
                            stopped_at=time.monotonic()
                            self.wait(motion,cameras,lambda:time.monotonic()-stopped_at>1.2 and motion.park_wheels(),'底盘停稳',None)
                            self.wait(motion,cameras,motion.wheels_parked,'X形车轮驻车与停稳',None)
                            anchor=np.asarray(motion.check()['pose']);station=row['board_id']
                        duration=motion.move_joints(row['q_rad']);started=time.monotonic()
                        def settled():
                            r=motion.check()
                            return time.monotonic()-started>=duration and max(abs(np.asarray(r['position'])-row['q_rad']))<.01
                        self.wait(motion,cameras,settled,'关节到位 '+row['id'],duration+30)
                        self.wait(motion,cameras,lambda:motion.stationary() is not None,'关节停稳 '+row['id'],None)
                        self.capture_one(motion,cameras,row,anchor)
            self.observations['complete']=True;self.persist()
        finally:
            if gc_was_enabled:gc.enable()
            write_json(self.dataset/'shutdown.json',dict(closed=motion is None or motion.closed,cancelled=self.stop))

    def align_first_station(self,motion,cameras):
        config=self.config.get('initial_alignment',{})
        if not config.get('enabled',False):return
        algorithm=InitialAlignment(self.nominal,self.nominal['rectified_K'],self.group,
            self.plan[0]['station'],config)
        last_exposure=None
        phase='起点自动对齐'
        def report(value):
            nonlocal phase
            phase=value;self.check(motion,phase)
        def observe(timeout):
            nonlocal last_exposure
            deadline=time.monotonic()+timeout
            while time.monotonic()<deadline:
                self.check(motion,phase)
                stable=motion.stationary()
                if stable is None:time.sleep(.02);continue
                data=self.read_images(cameras)
                if data is None:time.sleep(.02);continue
                record,_=data
                # Exposure must fall within continuously measured standstill;
                # a late detector result cannot refresh the acquisition time.
                after=motion.stationary(seconds=max(1.,(time.monotonic_ns()-stable[0])/1e9))
                if after is None:continue
                stamps=[record['cameras'][n]['exposure_monotonic_ns'] for n in algorithm.names]
                if (not all(stable[0]+200_000_000<=t<=after[1] for t in stamps)
                        or (last_exposure is not None and min(stamps)<=last_exposure)):
                    continue
                last_exposure=max(stamps)
                return record,list(motion.check()['pose'])
            raise TimeoutError('起点自动对齐：没有停稳曝光中的有效新观测')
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
            write_json(self.dataset/'initial_alignment.json',result)
        except BaseException as exc:
            write_json(self.dataset/'initial_alignment.json',dict(algorithm.diagnostics,aligned=False,error=repr(exc)))
            raise

    def capture_one(self,motion,cameras,row,anchor):
        end=time.monotonic()+30
        while time.monotonic()<end:
            self.check(motion,'停稳采集 '+row['id'])
            r=motion.check();p=np.asarray(r['pose'])
            translation=float(np.linalg.norm(p[:2]-anchor[:2]));yaw=float(abs(wrap(p[2]-anchor[2])))
            if translation>.002 or yaw>.002:
                write_json(self.dataset/'station_drift.json',dict(sample_id=row['id'],
                    anchor=np.asarray(anchor).tolist(),pose=p.tolist(),host_ns=r.get('host_ns'),
                    translation_m=translation,yaw_rad=yaw,translation_limit_m=.002,yaw_limit_rad=.002,
                    translation_exceeded=translation>.002,yaw_exceeded=yaw>.002,enforced=False))
                # Record-only: station drift no longer rejects or stops capture.
            stable=motion.stationary()
            if stable is None:
                waiting=time.monotonic()
                self.wait(motion,cameras,lambda:motion.stationary() is not None,'采图前等待重新停稳',None)
                end+=time.monotonic()-waiting
                continue
            data=self.read_images(cameras)
            if data is None:time.sleep(.02);continue
            record,images=data
            if not all(c['accepted'] for c in record['cameras'].values()):continue
            # Require measured stationarity to cover every exposure, including detection time.
            after=motion.stationary(seconds=max(1.,(time.monotonic_ns()-stable[0])/1e9))
            if after is None:continue
            qs=[];valid=True
            for camera in record['cameras'].values():
                t=camera['exposure_monotonic_ns']
                if not stable[0]+200_000_000<=t<=after[1]:valid=False;break
                try:q,status=motion.aligner.at_exposure(t,stationary=True)
                except ValueError:valid=False;break
                qs.append(q);camera.update(q_rad=list(q),joint_clock=status)
            if not valid or np.max(np.ptp(np.asarray(qs),axis=0))>.0005:continue
            record.update(id=row['id'],board_id=row['board_id'],split=row['split'],q_rad=np.mean(qs,axis=0).tolist(),
                          stationary_window_ns=list(after),station_odometry_diagnostic=r['pose'])
            save_images(self.dataset,row['id'],images)
            save_images(self.dataset/'raw',row['id'],self.raw_images)
            record['source_domain']=motion.check()['source_domain']
            self.observations['frames'].append(observation(record));self.persist()
            self.publisher.publish(record,images,len(self.observations['frames']),len(self.plan));return
        raise TimeoutError('No complete stationary synchronized board sample: '+row['id'])


def main():
    p=argparse.ArgumentParser();p.add_argument('--root',type=Path,required=True);p.add_argument('--group',required=True,choices=['front','rear']);p.add_argument('--publish',type=Path,required=True);p.add_argument('--dataset',type=Path,required=True)
    p.add_argument('--start-file',type=Path,required=True)
    a=p.parse_args();capture=Capture(a.root,a.group,a.publish,a.dataset)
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
