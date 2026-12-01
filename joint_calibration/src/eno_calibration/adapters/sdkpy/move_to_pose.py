"""Calibration binding to the shared registered MoveToPose task, not a controller."""
import ctypes as C
from dataclasses import asdict
import json
from pathlib import Path
from types import SimpleNamespace
import numpy as np
from ...paths import navigation_root, calibration_root
from eno_sdkpy.task_runtime import TaskRuntime
from eno_sdkpy.bindings import D3
from ...frame_contract import source_domain


class MoveToPose:
    def __init__(self, directory, config):
        self.directory=Path(directory)
        core=navigation_root()
        library=core/'adapters/sdkpy/build/libautodocking_api.so'
        if not library.is_file():
            raise RuntimeError('Missing MoveToPose runtime; run bash joint_calibration/tools/build_dependencies.sh')
        self.lib=C.CDLL(str(library));self.driver=None;self.runtime=None
        self.target=None;self.sequence=0;self.request_id=None;self.source_domain=None
        self.status={};self.command=np.zeros(3);self.arrived=False;self.idle=True
        p=C.POINTER(C.c_double)
        self.lib.sdk_driver_create_configured.argtypes=[C.c_char_p]*5
        self.lib.sdk_driver_create_configured.restype=C.c_void_p
        self.lib.sdk_driver_destroy.argtypes=[C.c_void_p]
        self.lib.sdk_driver_error.restype=C.c_char_p
        self.lib.sdk_driver_select_mode.argtypes=[C.c_void_p,C.c_int,p]
        self.lib.sdk_driver_process.argtypes=[C.c_void_p,p,p,p,C.c_double,p]
        self.frame=(C.c_double*40)()
        geometry=self.directory/'move_geometry.json';geometry.write_text(json.dumps(asdict(config)))
        app=calibration_root()/'configs/motion_app.yaml'
        try:
            self.driver=self.lib.sdk_driver_create_configured(*(str(x).encode() for x in
                (core,geometry,core/'configs/docking.json',core/'configs/charging.json',app)))
            if not self.driver:raise RuntimeError(self.lib.sdk_driver_error().decode())
            self.runtime=TaskRuntime(self.lib,core,core/'configs/charging.json',self.driver,app)
            # Resolve/record before starting the real-time owner; no per-tick file I/O.
            from eno_sdkpy.configuration import resolve
            resolved=resolve(core,core/'build','minco')
            (self.directory/'station_controller.json').write_text(json.dumps(dict(
                implementation='move_to_pose',runtime='cpp_task_runtime',configuration=self.runtime.configuration,
                execution_profile=resolved,collision_aware=False),indent=2))
        except BaseException:
            self.close();raise

    def bind_source(self,sample):
        domain=source_domain(**{k:getattr(sample,k) for k in ('clock_id','odom_epoch','odom_frame','base_frame')})
        if self.source_domain is not None and domain!=self.source_domain:
            raise RuntimeError('MoveToPose source domain changed; rebuild calibration session')
        self.source_domain=domain
        return dict(domain)

    def reset(self,steer):
        s=(C.c_double*4)(*steer)
        if self.lib.sdk_driver_select_mode(self.driver,0,s):raise RuntimeError(self.lib.sdk_driver_error().decode())

    def step(self,pose,velocity,steer,wheels,target,stamp,dt):
        s=(C.c_double*8)(*steer);w=(C.c_double*4)(*wheels)
        self.runtime.observe(D3(*pose),D3(*velocity),s,w,stamp)
        if target is None:
            if self.target is not None:self.runtime.stop();self.target=None
        elif self.target is None or not np.array_equal(target,self.target):
            self.sequence+=1;self.request_id=f'calibration-move-{self.sequence}'
            self.runtime.submit(dict(id=self.request_id,kind='move_to_pose',goal=list(target)))
            self.target=np.asarray(target,dtype=float).copy()
        self.status=self.runtime.step(dt,self.frame)
        self.command=(np.zeros(3) if self.status["phase"] in ("idle","stopping","failed")
                      else np.array(self.runtime.output.command))
        self.idle=self.status['phase'] in ('idle','failed')
        self.arrived=(self.target is not None and self.status['id']==self.request_id and self.status['state']=='succeeded')
        if self.target is not None and self.status['state'] in ('failed','rejected'):
            raise RuntimeError('MoveToPose failed: '+self.status.get('reason',''))
        a=np.ctypeslib.as_array(self.frame)
        return SimpleNamespace(steer_positions=a[3:7].copy(),wheel_velocities=a[7:11].copy(),
            steer_transition_state=('normal','braking','reorienting')[int(a[34])])

    def hold(self,steer,wheels,dt):
        # Only startup without odometry; never issue a motion target without observation.
        if self.target is not None:raise RuntimeError('Missing odometry during MoveToPose')
        s=(C.c_double*4)(*steer);w=(C.c_double*4)(*wheels)
        if self.lib.sdk_driver_process(self.driver,D3(),s,w,dt,self.frame):
            raise RuntimeError(self.lib.sdk_driver_error().decode())
        a=np.ctypeslib.as_array(self.frame)
        return SimpleNamespace(steer_positions=a[3:7].copy(),wheel_velocities=a[7:11].copy(),steer_transition_state='normal')

    def close(self):
        try:
            if self.runtime is not None:
                (self.directory/'move_final_status.json').write_text(json.dumps(self.status,indent=2))
                self.runtime.close();reports=[]
                while (report:=self.runtime.pop_report()) is not None:
                    if report[0] is not None:raise RuntimeError('Unexpected navigation owner in calibration')
                    reports.append(report[1])
                (self.directory/'move_reports.json').write_text(json.dumps(reports,indent=2))
        finally:
            if self.runtime is not None:self.runtime.destroy();self.runtime=None
            if self.driver:self.lib.sdk_driver_destroy(self.driver);self.driver=None
