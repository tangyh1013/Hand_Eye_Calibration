"""SDK-owned control/odometry; calibration owns only bounded station requests."""
from collections import deque
import json
from pathlib import Path
import threading
import time
import numpy as np
from eno_sdkpy.clock import JointTimeAligner
from eno_sdkpy.configuration import SDK_BASE_WAIST_CONFIG, SDK_BASE_WAIST_CONTROLLERS, configure_base_waist
from eno_sdkpy.session import SdkSession


def sdk_root():
    import stark_sdk_py
    return Path(stark_sdk_py.__file__).resolve().parents[2]


def source_config():
    return sdk_root()/SDK_BASE_WAIST_CONFIG


def wrap(a):
    return (a+np.pi)%(2*np.pi)-np.pi


def station_targets(plan, initial_pose, group):
    """Anchor first station to measured odometry, never to simulation world truth."""
    first=plan[0]['station']; initial_pose=np.asarray(initial_pose,float)
    angle=initial_pose[2]-np.deg2rad(first['yaw_offset_deg'])-(np.pi if group=='rear' else 0)
    c,s=np.cos(angle),np.sin(angle); rotation=np.array([[c,-s],[s,c]])
    result={}
    for row in plan:
        station=row['station']; offset=np.array([first['distance_axis_m']-station['distance_axis_m'],station['lateral_m']-first['lateral_m']])
        pose=np.r_[initial_pose[:2]+rotation@offset,wrap(initial_pose[2]+np.deg2rad(station['yaw_offset_deg']-first['yaw_offset_deg']))]
        key=row['board_id']
        if key in result and not np.allclose(result[key],pose):raise ValueError('Inconsistent station identity')
        result[key]=pose
    return result


class JointTrajectory:
    """SDK-equivalent quintic, evaluated analytically without callback I/O."""
    def __init__(self,start,target,velocity_limit,acceleration_limit=.3, *, speed_cap=.15, minimum_duration=2.):
        self.start=np.asarray(start,float); self.target=np.asarray(target,float); self.delta=self.target-self.start
        limit=np.minimum(np.asarray(velocity_limit,float),speed_cap)
        if np.any(limit<=0) or not np.isfinite(limit).all():raise ValueError('Invalid joint speed limits')
        durations=[minimum_duration,np.max(1.875*abs(self.delta)/limit)]
        if acceleration_limit is not None:
            if not np.isfinite(acceleration_limit) or acceleration_limit<=0:
                raise ValueError('Invalid joint acceleration limit')
            durations.append(np.sqrt(np.max(5.774*abs(self.delta)/acceleration_limit)))
        self.duration=float(max(durations))

    def at(self,t):
        u=float(np.clip(t/self.duration,0,1))
        q=self.start+self.delta*(u*u*u*(10+u*(-15+6*u)))
        v=self.delta*(30*u*u*(1-u)**2/self.duration)
        a=self.delta*(60*u*(1-u)*(1-2*u)/self.duration**2)
        return q,v,a


class MotionService:
    """One SDK runtime thread; caller handles image work, lifecycle and persistence."""
    def __init__(self, directory, nominal, plan, *, simulation=False, experimental_fast=False, interface=None):
        if experimental_fast and not simulation:raise ValueError("Fast profile requires simulation")
        self.interface = ('lo' if simulation else 'eth0') if interface is None else interface
        if not isinstance(self.interface,str) or not self.interface.strip():
            raise ValueError('Calibration requires an explicit DDS network interface')
        self.station_controller='move_to_pose'
        self.native_move=None
        self.odometry_service=None
        self.experimental_fast=experimental_fast
        self.directory=Path(directory);self.nominal=nominal;self.plan=plan;self.simulation=simulation
        self.lock=threading.RLock();self.history=deque(maxlen=12000);self.deadlines=[]
        self.aligner=JointTimeAligner();self.error=None;self.session=None;self.robot=None;self.joint=None;self.thread=None
        self.base_target=None;self.trajectory=None;self.q_hold=None;self.trajectory_start=0.
        self.heartbeat=time.monotonic();self.odom_key=None;self.odom_changed=time.monotonic();self.odom_stamp=None
        self.closed=False;self.stopping=False;self.parking=None;self.steering=None

    def __enter__(self):
        from .preflight import require_telemetry
        require_telemetry()
        from stark_sdk_py.control.mobile_base_control.mobile_base_post_processor import MobileBaseCommandProcessor,MobileBasePostProcessConfig
        cfg=json.loads(source_config().read_text())
        original=cfg['controllers']['mobile_base']
        self.processor=MobileBaseCommandProcessor(MobileBasePostProcessConfig.from_controller_config(original))
        from .parking import WheelParking
        self.parking=WheelParking(self.processor.config,sdk_root()/original['urdf_path'],self.make_parking_trajectory, speed_cap=1.)
        if self.simulation:
            from .steering import SteerTransition
            import xml.etree.ElementTree as ET
            from .parking import STEER_NAMES
            joints={j.attrib['name']:j for j in ET.parse(sdk_root()/original['urdf_path']).getroot().findall('joint')}
            self.steering=SteerTransition(JointTrajectory,[float(joints[n].find('limit').attrib['velocity']) for n in STEER_NAMES])
        cfg=configure_base_waist(cfg,self.interface)
        if self.simulation:
            cfg['mode']='sim'
            cfg['controllers']['mobile_base']['odometry_network_correction']=False
        path=self.directory/'sdk_control_config.json';path.write_text(json.dumps(cfg,indent=2))
        try:
            from .move_to_pose import MoveToPose
            self.native_move=MoveToPose(self.directory,self.processor.config)
            self.session=SdkSession.open(path,interface=self.interface,simulation=self.simulation,
                controllers=SDK_BASE_WAIST_CONTROLLERS,odometry_network_correction=None)
            self.robot=self.session.robot
            self.base=self.robot.get_advanced_mobile_base_controller();self.waist=self.robot.get_advanced_waist_controller()
            if self.base is None or self.waist is None:raise RuntimeError('Expected SDK advanced base and waist')
            from eno_localization.sources.sdk import SdkOdometryService
            from ...paths import navigation_root
            profile=navigation_root()/'configs/odometry_standstill.json'
            odometry_config=json.loads(profile.read_text())
            self.odometry_service=SdkOdometryService(self,None,odometry_config)
            self.odometry_service.start();self.odometry_service.wait_ready(0.)
            (self.directory/'odometry_configuration.json').write_text(json.dumps(dict(source=str(profile),settings=odometry_config),indent=2))
            self.joint=self.session.joint_command('waist')
            model=self.waist.robot.model
            names=list(model.names)[1:]
            if names!=[j['name'] for j in self.nominal['chain']]:raise ValueError('SDK/nominal joint ordering mismatch: '+str(names))
            self.lower,self.upper=map(np.asarray,self.waist.kinematics.get_joint_limits())
            self.velocity_limit=np.asarray(model.velocityLimit)
            for row in self.plan:self.validate_q(row['q_rad'])
            self.robot.add_control_loop(self._tick,self.base,self.waist,control_fps=100)
            self.thread=threading.Thread(target=self._run,name='calibration-sdk-runtime',daemon=False);self.thread.start()
            return self
        except BaseException:
            self.close();raise

    def validate_q(self,q):
        q=np.asarray(q,float)
        if q.shape!=(4,) or not np.isfinite(q).all() or np.any(q<self.lower) or np.any(q>self.upper):
            raise ValueError('Joint target exceeds actual SDK URDF limits')

    def _run(self):
        try:self.robot.run_control_loops()
        except BaseException as exc:self.error=exc
        finally:
            if not self.stopping and self.error is None:self.error=RuntimeError('SDK runtime exited unexpectedly')

    def _tick(self,loop,base,waist):
        now=time.monotonic();now_ns=time.monotonic_ns()
        if now-self.heartbeat>5:raise TimeoutError('Capture coordinator stopped responding')
        if loop.dt>.05:
            import resource, gc
            counters=resource.getrusage(resource.RUSAGE_THREAD)
            self.deadlines.append(dict(host_ns=now_ns,interval_s=loop.dt,budget_s=.05,excess_s=loop.dt-.05,
                decision='fault SDK runtime',thread_cpu_s=time.thread_time(),gc_counts=list(gc.get_count()),
                voluntary_context_switches=counters.ru_nvcsw,involuntary_context_switches=counters.ru_nivcsw,
                minor_faults=counters.ru_minflt,major_faults=counters.ru_majflt,
                cause='unknown; interval alone does not identify blocking source'))
            raise TimeoutError('Control interval exceeded 50 ms')
        joint=waist.get_state();base.refresh_state();raw=base.get_feedback()
        now_ns=time.monotonic_ns()
        for state in (joint,raw.joints):
            if state.sequence<=0 or not 0<=now_ns-state.published_monotonic_ns<=200_000_000:
                raise TimeoutError('Stale motor feedback')
        self.aligner.observe_state(joint)
        sample=self.odometry_service.read(base,now)
        odom=base.odometry.get_state()
        pose=twist=None
        if sample is not None:
            self.native_move.bind_source(sample)
            key=(odom.epoch,odom.frame_revision)
            if self.odom_key is not None and self.odom_key!=key:raise RuntimeError('Odometry origin/reset changed during calibration')
            self.odom_key=key
            if odom.stamp_s!=self.odom_stamp:self.odom_changed=now;self.odom_stamp=odom.stamp_s
            if now-self.odom_changed>.2:raise TimeoutError('Stale odometry')
            pose=np.asarray(sample.pose);twist=np.asarray(odom.twist_xywz)
        with self.lock:
            if self.q_hold is None:
                self.q_hold=np.asarray(joint.position).copy()
                self.processor.reset(base.get_state().position[:4])
                if self.native_move:self.native_move.reset(base.get_state().position[:4])
            target=self.base_target;trajectory=self.trajectory;start=self.trajectory_start
            q,v,a=(self.q_hold,np.zeros(4),np.zeros(4)) if trajectory is None else trajectory.at(now-start)
        measured=base.get_state()  # SDK kinematic order: LF/RF/LB/RB steer, then drive.
        with self.lock:
            parked_command=self.parking.update(now,measured.position[:4])
            parking_phase=self.parking.phase
            if self.parking.reset_pending:
                self.processor.reset(measured.position[:4]);self.parking.reset_pending=False
                if self.native_move:self.native_move.reset(measured.position[:4])
        # Tick the task even during a wheel reorientation or park, so feedback,
        # cancellation and measured-stop ownership transitions are never skipped.
        if pose is None:
            if target is not None:raise RuntimeError('No odometry for MoveToPose')
            native_frame=self.native_move.hold(measured.position[:4],measured.velocity[4:],loop.dt)
        else:
            native_frame=self.native_move.step(pose,sample.velocity,np.r_[measured.position[:4],measured.velocity[:4]],measured.velocity[4:],target,sample.stamp,loop.dt)
        command=self.native_move.command
        if parked_command is None:
            def next_frame():return native_frame
            if self.steering is None:
                frame=next_frame()
                desired_steer,wheel_velocity,steer_velocity=frame.steer_positions,frame.wheel_velocities,np.zeros(4)
            else:
                desired_steer,wheel_velocity,steer_velocity=self.steering.command(now,measured.position[:4],self.processor,next_frame)
            base.set_steer_and_wheel(desired_steer,wheel_velocity,steer_vel=steer_velocity)
        else:
            if self.steering is not None:self.steering.clear()
            desired_steer,steer_velocity=parked_command
            base.set_steer_and_wheel(desired_steer,np.zeros(4),steer_vel=steer_velocity)
        self.joint.send(q,v,a)
        record=dict(host_ns=now_ns,source_time_ns=int(joint.source_time_ns),
                    received_unix_ns=int(joint.received_unix_ns),published_monotonic_ns=int(joint.published_monotonic_ns),
                    position=np.asarray(joint.position).tolist(),velocity=np.asarray(joint.velocity).tolist(),
                    pose=None if pose is None else pose.tolist(),twist=None if twist is None else twist.tolist())
        record.update(parking_phase=parking_phase,steer_position=list(measured.position[:4]),
                      steer_velocity=list(measured.velocity[:4]),wheel_velocity=list(measured.velocity[4:]),
                      requested_steer=np.asarray(desired_steer).tolist(),station_controller=self.station_controller,requested_twist=command.tolist(),
                      move_arrived=self.native_move.arrived,move_idle=self.native_move.idle,
                      move_target=None if target is None else np.asarray(target).tolist(),
                      move_phase=self.native_move.status.get('phase','idle'),
                      task_velocity=None if sample is None else list(sample.velocity),
                      source_domain=self.native_move.source_domain)
        with self.lock:self.history.append(record)

    def check(self):
        self.heartbeat=time.monotonic()
        if self.error is not None:raise RuntimeError('SDK control failed') from self.error
        with self.lock:
            if not self.history:return None
            r=self.history[-1]
        if time.monotonic_ns()-r['host_ns']>200_000_000:raise TimeoutError('Control feedback stale')
        return r

    def move_base(self,target):
        with self.lock:
            if self.check() is None:raise RuntimeError('Motion not initialized')
            if self.parking is not None and (self.parking.requested or self.parking.phase!='driving'):
                raise RuntimeError('Release wheel parking before driving')
            if self.native_move and self.stationary() is None:return False
            value=np.asarray(target,float)
            if value.shape!=(3,) or not np.isfinite(value).all():raise ValueError('Invalid base target')
            self.base_target=value.copy()
            return True

    def base_arrived(self,target):
        r=self.check()
        return (r is not None and r.get('move_arrived',False) and r.get('move_target') is not None
                and np.array_equal(np.asarray(r['move_target']),np.asarray(target)))

    def park_wheels(self):
        with self.lock:
            if self.base_target is not None:raise RuntimeError('Clear base target before wheel parking')
            if self.stationary() is None or not self.check().get('move_idle',False):return False
            self.parking.requested=True
            return True

    def release_wheels(self):
        """Try the readiness check and request together; False means keep waiting."""
        with self.lock:
            if not self.wheels_parked():return False
            self.parking.requested=False
            return True

    def wheels_parked(self):
        r=self.check()
        return (r is not None and r.get('parking_phase')=='parked'
                and max(abs(np.asarray(r['steer_position'])-r['requested_steer']))<.01
                and self.stationary() is not None)

    def wheels_released(self):
        r=self.check()
        return r is not None and r.get('parking_phase')=='driving' and self.stationary() is not None

    def make_parking_trajectory(self,start,target,velocity_limit):
        # Wheel parking has its own speed cap; waist sampling stays unchanged.
        return JointTrajectory(start,target,velocity_limit,.6,
            speed_cap=1.,minimum_duration=.3 if self.experimental_fast else 2.)

    def make_trajectory(self,start,target,velocity_limit):
        return JointTrajectory(start,target,velocity_limit,1.6 if self.experimental_fast else .3,
            speed_cap=.8 if self.experimental_fast else .15,minimum_duration=.3 if self.experimental_fast else 2.)

    def move_joints(self,target):
        self.validate_q(target);r=self.check()
        trajectory=self.make_trajectory(r['position'],target,self.velocity_limit)
        with self.lock:
            self.q_hold=np.asarray(target,float);self.trajectory=trajectory;self.trajectory_start=time.monotonic()
        return trajectory.duration

    def stationary(self,seconds=1.):
        latest=self.check()
        if latest is None:return None
        now=latest['host_ns'];begin=now-int(seconds*1e9)
        with self.lock:rows=[r for r in self.history if r['host_ns']>=begin]
        if len(rows)<2 or rows[0]['host_ns']>begin+30_000_000 or any(r['pose'] is None for r in rows):return None
        if max(np.diff([r['host_ns'] for r in rows]))>50_000_000:return None
        if all('steer_position' in r for r in rows):
            steer=np.asarray([r['steer_position'] for r in rows]);sv=np.asarray([r['steer_velocity'] for r in rows]);wv=np.asarray([r['wheel_velocity'] for r in rows])
            if np.max(np.ptp(steer,axis=0))>.002 or np.max(abs(np.mean(sv,axis=0)))>.01 or np.max(abs(wv))>.01:return None
            if any(r['parking_phase'] in ('parking','releasing') for r in rows):return None
            if any(r['parking_phase']=='parked' and max(abs(np.asarray(r['steer_position'])-r['requested_steer']))>=.01 for r in rows):return None
        q=np.array([r['position'] for r in rows]);dq=np.array([r['velocity'] for r in rows]);tw=np.array([r['twist'] for r in rows]);p=np.array([r['pose'] for r in rows])
        if self.simulation:
            joint_motion=np.max(abs(np.mean(dq,axis=0)))>.003 or np.max(np.ptp(q,axis=0))>.002
        else:
            joint_motion=np.max(abs(dq))>.01 or np.max(np.ptp(q,axis=0))>.0005
        if (joint_motion or
            np.max(np.linalg.norm(tw[:,:2],axis=1))>.003 or (abs(np.mean(tw[:,2])) if self.simulation else np.max(abs(tw[:,2])))>.005 or
            np.max(np.ptp(p[:,:2],axis=0))>.001 or np.max(abs(wrap(p[:,2]-p[0,2])))>.001):return None
        return rows[0]['host_ns'],now

    def close(self):
        if self.closed:return
        self.stopping=True
        try:
            if self.robot is not None:
                try:self.robot.stop()
                finally:self.session.close()
        finally:
            if self.thread is not None:self.thread.join(timeout=3)
            if self.thread is not None and self.thread.is_alive():raise RuntimeError('SDK thread did not stop')
            if self.native_move:self.native_move.close()
            if self.odometry_service:self.odometry_service.request_stop();self.odometry_service.close()
            # Persist deadline evidence outside the control callback, including zero-event runs.
            (self.directory/'deadline_diagnostics.json').write_text(json.dumps(dict(
                events=self.deadlines,neighboring_control_records=list(self.history)[-200:] if self.deadlines else [],
                budget_s=.05,scope='SDK callback interval; causes are not inferred from wall time'),indent=2))
        self.closed=True

    def __exit__(self,*args):self.close()
