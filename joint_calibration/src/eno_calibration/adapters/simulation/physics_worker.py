"""Automatic physical calibration: SDK feedback gates capture, never scene truth."""
from ...frame_contract import annotate
import argparse,gc,fcntl,json,os,signal,subprocess,sys,time
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
import cv2,numpy as np
from ...storage import write_json,save_images
from ...retention import observation
from ...preview import Publisher
from ...rectification import BoardPose
from ...checkerboard import (MIN_CORNER_SPACING_P10_PX, MIN_INNER_CORNER_MARGIN_PX, detect,
                             grid_image_quality, native_corners, object_points)
from ..sdkpy.motion import MotionService,station_targets,wrap
from .visual_station import VisualStation,VisualStationError
from .intrinsics import detector_intrinsics, render_intrinsics
from eno_sdkpy.cameras import ServiceFrameReader
from ...geometry import camera_order

class PhysicalCapture:
    def __init__(self,root,group,folder,publish,plan=None,experimental_fast=False,physics_dt=.001,
                 front_intrinsics=None):
        self.root=root;self.group=group;self.folder=folder;self.publish=publish;folder.mkdir()
        self.plan=plan or json.loads((root/'configs'/group/'plan.json').read_text());self.stop=False;self.motion=None;self.simulator=None
        self.experimental_fast=experimental_fast
        if experimental_fast:
            from .sampling_order import order_plan
            self.plan=order_plan(self.plan)
        self.started=time.monotonic();self.phase_events=[];self.rejected_count=0
        self.image_pool=None
        cv2.setNumThreads(2)
        self.frames=None  # on-demand shared-memory reader; no background thread beside the SDK control thread
        self.nominal=annotate(json.loads((root/'configs'/group/'nominal.json').read_text()))
        self.observations=dict(complete=False,frames=[],physics_stepped=True)
        self.publisher=Publisher(publish,json.loads((root/'configs/web.json').read_text()),False)
        sim_config=json.loads((root/'configs/simulation.json').read_text())
        self.nominal['detector']['rectified_size']=sim_config.get('rectified_size',[self.nominal['detector']['width'],self.nominal['detector']['height']])
        self.last_sequence=-1
        asset=root/'assets/simulation'/group;truth=json.loads((asset/'checkerboard/dataset/truth.json').read_text())
        cfg=json.loads((asset/'render_config.json').read_text())
        names = camera_order(self.nominal)
        optics = render_intrinsics(root, names, cfg, front_intrinsics)
        self.nominal['native_intrinsics'] = {
            name: detector_intrinsics(self.nominal['detector'], lens) for name, lens in optics.items()
        }
        self.rectifiers = {name: BoardPose(intr) for name, intr in self.nominal['native_intrinsics'].items()}
        self.nominal['rectified_K'] = self.rectifiers[names[0]].K.tolist()
        cfg.update(schema_version=2,fps=30,jpeg_quality=100,render_rate_limit=True,cameras={},kinematics={'joints':self.nominal['chain']},apriltag={'enabled':False})
        cfg['hidden_visual_bodies']=sorted({g['body'] for g in cfg['hidden_shell_geoms']})
        for name,T in truth['cameras'].items():
            T=np.array(T);cfg['cameras'][name]=dict(parent_body=self.nominal['camera_parents'][name],parent_from_optical=dict(rotation=T[:3,:3].tolist(),position_m=T[:3,3].tolist()),intrinsics=optics[name])
        fixture=dict(physics_dt=physics_dt,world_from_board=truth['world_from_board'],initial_root=truth['world_from_base_root'][self.plan[0]['id']],
                     station_roots=list(truth['world_from_base_root'].values()),publish=str(publish))
        self.camera_config=cfg
        write_json(folder/'simulation_intrinsics.json', dict(
            front_factory_intrinsics=None if front_intrinsics is None else str(front_intrinsics.resolve()),
            resolution=[cfg['width'], cfg['height']], cameras=optics,
        ))
        for name,value in [('nominal',self.nominal),('plan',self.plan),('camera_config',cfg),('fixture',fixture),('observations',self.observations)]:write_json(folder/(name+'.json'),value)
        self.progress(self.plan[0],'启动物理仿真')

    def progress(self,row,phase):
        write_json(self.folder/'progress.json',dict(id=row['id'],board_id=row['board_id'],phase=phase,captured=len(self.observations['frames']),total=len(self.plan)))

    def check(self):
        if self.stop:raise InterruptedError('Physical calibration cancelled')
        if self.simulator is not None:
            if self.simulator.poll() is not None:
                raise RuntimeError('SDK physics simulator exited; inspect physics.log')
            try:
                status = json.loads((self.folder/'camera/status.json').read_text())
            except FileNotFoundError:
                status = {}
            if status.get('state') == 'failed':
                raise RuntimeError('Simulation camera renderer failed: ' + status['error'])
        if self.motion is not None:self.motion.check()

    def frame(self):
        """One untorn read of the camera group's shared-memory frame, or None."""
        if self.frames is not None and self.frames.owner_gone():self.close_frames()
        if self.frames is None:
            cfg=self.camera_config
            # The owner publishes a segment only once its header is complete; a mismatch is an error.
            try:self.frames=ServiceFrameReader(self.folder/'camera',list(cfg['cameras']),cfg['width'],cfg['height'])
            except FileNotFoundError:return None
        return self.frames.read()  # None while the frame is unchanged: nothing is copied

    def close_frames(self):
        if self.frames is not None:self.frames.close();self.frames=None

    def images(self,min_stamp=None, *, native=False):
        frame=self.frame()
        if frame is None:return None
        _,raw_meta,frames=frame
        meta=json.loads(raw_meta)
        if min_stamp is not None and meta['source_time_s']<min_stamp:return None
        if meta['sequence']==self.last_sequence:return None
        self.last_sequence=meta['sequence'];images={};record=dict(id='preview',cameras={})
        if self.image_pool is None:self.image_pool=ThreadPoolExecutor(max_workers=4,thread_name_prefix='calibration-image')
        for name,rect,camera_record in self.image_pool.map(self.process_camera,[(name,frames[name]) for name in self.nominal['cameras']]):
            images[name]=rect;record['cameras'][name]=camera_record
        if native and all(camera['accepted'] for camera in record['cameras'].values()):
            for name, camera in record['cameras'].items():
                rectifier = self.rectifiers[name]
                quality = grid_image_quality(camera['pixels'], images[name].shape)
                camera['corner_quality'] = quality
                if (quality['spacing_p10_px'] < MIN_CORNER_SPACING_P10_PX
                        or quality['margin_px'] < MIN_INNER_CORNER_MARGIN_PX):
                    camera.update(accepted=False, reason='insufficient_corner_spacing_or_margin')
                    continue
                corners = native_corners(frames[name], np.asarray(camera['pixels']), rectifier.K, rectifier.cfg)
                if corners is not None:
                    camera['native_pixels'] = corners.tolist()
        self.publisher.publish(record,images,len(self.observations['frames']),len(self.plan))
        return record,images,meta

    def process_camera(self,item):
        name,raw=item
        rect=cv2.remap(raw,*self.rectifiers[name].maps,cv2.INTER_LINEAR)
        points,details=detect(cv2.cvtColor(rect,cv2.COLOR_BGR2GRAY))
        return name,rect,dict(accepted=points is not None,reason=details['reason'],pixels=[] if points is None else points.tolist(),object_points=[] if points is None else object_points().tolist())

    def wait(self,predicate,row,phase,timeout=90,render=True):
        self.progress(row,phase);deadline=None if timeout is None else time.monotonic()+timeout;last_render=0.
        while deadline is None or time.monotonic()<deadline:
            self.check()
            if predicate():return
            if render and time.monotonic()-last_render>1:
                self.images();last_render=time.monotonic()
            time.sleep(.02)
        raise TimeoutError(phase+' timeout')

    def run(self):
        locks=[];closed=False;forced_kill=False;gc_enabled=gc.isenabled()
        try:
            for name in ['/tmp/eno-sdkpy-mujoco-docking.lock','/tmp/eno-sdkpy-controller.lock']:
                lock=open(name,'a');fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB);locks.append(lock)
            with (self.folder/'physics.log').open('w') as log:
                env = os.environ.copy()
                if not hasattr(cv2, 'undistortPointsIter'):
                    compat = Path(__file__).with_name('renderer_compat')
                    env['PYTHONPATH'] = os.pathsep.join([str(compat), env.get('PYTHONPATH', '')])
                self.simulator=subprocess.Popen([sys.executable,'-m','eno_calibration.adapters.simulation.physics_sim','--directory',str(self.folder)],stdout=log,stderr=subprocess.STDOUT,env=env)
                self.wait(lambda:(self.folder/'physics_ready.json').exists(),self.plan[0],'等待物理场景',60,False)
                self.nominal=annotate(json.loads((self.folder/'nominal.json').read_text()))
                write_json(self.folder/'nominal.json',self.nominal)
                gc.collect();gc.disable()  # Match existing SdkApplication control-loop policy.
                self.motion=MotionService(self.folder,self.nominal,self.plan,simulation=True,experimental_fast=self.experimental_fast)
                with self.motion as motion:
                    self.wait(lambda:motion.check() is not None and motion.check()['pose'] is not None,self.plan[0],'等待SDK反馈',20)
                    targets=station_targets(self.plan,motion.check()['pose'],self.group);station=None;anchor=None
                    for row in self.plan:
                        self.check()
                        if row['board_id']!=station:
                            target=targets[row['board_id']]
                            if station is not None:
                                self.wait(motion.release_wheels,row,'站位切换前确认停稳',None)
                                self.wait(lambda:motion.wheels_released() and motion.move_base(target),row,'解除车轮驻车',None)
                            self.wait(lambda:motion.move_base(target),row,'启动MoveToPose站位任务',None)
                            def arrived():return motion.base_arrived(target)
                            self.wait(arrived,row,'底盘行驶到站位')
                            with motion.lock:motion.base_target=None
                            stopped=time.monotonic()
                            self.wait(lambda:time.monotonic()-stopped>1.2 and motion.park_wheels(),row,'底盘停稳',None)
                            self.wait(motion.wheels_parked,row,'X形车轮驻车与停稳',None)
                            anchor=None;station=row['board_id']
                            self.visual_station=VisualStation(camera_order(self.nominal)[:2], self.nominal['rectified_K'])
                        duration=motion.move_joints(row['q_rad']);begin=time.monotonic()
                        self.wait(lambda:time.monotonic()-begin>=duration and max(abs(np.asarray(motion.check()['position'])-row['q_rad']))<.02,row,'关节运动到位',duration+40)
                        self.wait(lambda:motion.stationary() is not None,row,'关节停稳',None)
                        if anchor is None:anchor=np.asarray(motion.check()['pose']).copy()
                        self.capture(row,anchor)
                closed=True
                self.observations['complete']=True;write_json(self.folder/'observations.json',self.observations)
                self.progress(self.plan[-1],'采集完成')
        except BaseException as exc:
            write_json(self.folder/'error.json',dict(error=repr(exc),sdk_error=repr(self.motion.error) if self.motion else None,frames=len(self.observations['frames'])))
            raise
        finally:
            if self.simulator is not None and self.simulator.poll() is None:
                self.simulator.terminate()
                try:self.simulator.wait(timeout=15)
                except subprocess.TimeoutExpired:
                    self.simulator.kill();self.simulator.wait();forced_kill=True
            if getattr(self,'image_pool',None) is not None:self.image_pool.shutdown(wait=True,cancel_futures=True)
            if getattr(self,'frames',None) is not None:self.close_frames()
            write_json(self.folder/'shutdown.json',dict(closed=not forced_kill and (closed or self.motion is None or self.motion.closed),cancelled=self.stop,physics_stepped=True))
            for lock in reversed(locks):lock.close()
            if gc_enabled:gc.enable()

    def capture(self,row,anchor):
        self.progress(row,'停稳采集');min_stamp=self.motion.check()['source_time_ns']/1e9;deadline=time.monotonic()+40
        while time.monotonic()<deadline:
            self.check();r=self.motion.check();p=np.array(r['pose'])

            if self.motion.stationary() is None:
                min_stamp = r['source_time_ns']/1e9
                time.sleep(.02)
                continue
            result=self.images(min_stamp, native=True)
            if result is None:time.sleep(.02);continue
            record,images,meta=result
            if meta['source_time_s']<min_stamp:continue
            if not all(c['accepted'] for c in record['cameras'].values()):
                continue
            if self.motion.stationary() is None:continue
            try:
                drift = self.visual_station.check(record)
            except VisualStationError as exc:
                self.rejected_count+=1
                continue
            q=[meta['joint_exposure']['positions_rad'][j['name']] for j in self.nominal['chain']]
            record.update(id=row['id'],board_id=row['board_id'],split=row['split'],q_rad=q)
            record['capture_quality'] = dict(source_time_s=meta['source_time_s'], frame_sequence=meta['sequence'],
                                             chassis_board_pose_drift=drift)
            save_images(self.folder,row['id'],images)
            record['source_domain']=self.motion.check()['source_domain']
            self.observations['frames'].append(observation(record));write_json(self.folder/'observations.json',self.observations)
            self.publisher.publish(record,images,len(self.observations['frames']),len(self.plan));return
        raise TimeoutError('未收到停稳后的四路完整棋盘图像: '+row['id'])

def main():
    p=argparse.ArgumentParser();p.add_argument('--root',type=Path,required=True);p.add_argument('--group',required=True);p.add_argument('--dataset',type=Path,required=True);p.add_argument('--publish',type=Path,required=True);p.add_argument('--plan',type=Path)
    p.add_argument('--experimental-fast',action='store_true')
    p.add_argument('--physics-dt',type=float,default=.001)
    p.add_argument('--front-intrinsics',type=Path)
    a=p.parse_args();capture=PhysicalCapture(a.root,a.group,a.dataset,a.publish,json.loads(a.plan.read_text()) if a.plan else None,experimental_fast=a.experimental_fast,physics_dt=a.physics_dt,front_intrinsics=a.front_intrinsics)
    def stop(*_):capture.stop=True
    signal.signal(signal.SIGTERM,stop);signal.signal(signal.SIGINT,stop);capture.run()
if __name__=='__main__':main()
