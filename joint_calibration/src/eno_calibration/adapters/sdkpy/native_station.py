"""Simulation experiment: thin binding to complete native trajectory/follower/wheel modules."""
import ctypes as C
from dataclasses import asdict
import json
from pathlib import Path
from types import SimpleNamespace
import numpy as np
from ...paths import navigation_root


class NativeStation:
    def __init__(self, directory, config, *, policy="fast_raw"):
        core=navigation_root()
        self.lib=C.CDLL(str(core/'adapters/sdkpy/build/libcalibration_station_api.so'))
        p=C.POINTER(C.c_double); self.pointer=p
        declarations={
            'create':([C.c_char_p,C.c_char_p,C.c_char_p],C.c_void_p),
            'reset':([C.c_void_p,p],C.c_int),
            'command':([C.c_void_p,p,p,p,C.c_double,p],C.c_int),
            'process':([C.c_void_p,p,p,p,C.c_double,p],C.c_int),
            'destroy':([C.c_void_p],None),
            'error':([],C.c_char_p),
        }
        for name,(args,result) in declarations.items():
            f=getattr(self.lib,'calibration_station_'+name);f.argtypes=args;f.restype=result
        from eno_sdkpy.configuration import resolve
        resolved=resolve(core,core/'build','fast')
        (Path(directory)/'native_station_configuration.json').write_text(json.dumps(resolved,indent=2))
        path=Path(directory)/'native_station_geometry.json';path.write_text(json.dumps(asdict(config),indent=2))
        self.handle=self.lib.calibration_station_create(str(core).encode(),str(path).encode(),policy.encode())
        if not self.handle:raise RuntimeError(self.lib.calibration_station_error().decode())
        (Path(directory)/'station_controller.json').write_text(json.dumps(dict(
            implementation='native_minco',trajectory='MINCO single segment + Fast segment_command',
            execution='SdkCommandDriver Fast profile + original calibration SteerTransition',
            sdk_policy=policy,inherited_navigation_policy=resolved['request']['sdk_policy'],
            max_speed=.2,max_yaw=1.,trajectory_accel=.3,trajectory_yaw_accel=.6,
            native_zero_velocity_threshold=.0001,
            acceleration_limits='intersection of native and native_station_geometry.json',
            sway_lqr='native navigation has no Python IMU sway correction',simulation_only=True),indent=2))

    def array(self, values, count):
        a=np.ascontiguousarray(values,dtype=np.float64)
        if a.shape!=(count,) or not np.isfinite(a).all():raise ValueError('Invalid native station vector')
        return a

    def ptr(self,a):return a.ctypes.data_as(self.pointer)

    def checked(self,result):
        if result:raise RuntimeError(self.lib.calibration_station_error().decode())

    def reset(self,steer):
        s=self.array(steer,4);self.checked(self.lib.calibration_station_reset(self.handle,self.ptr(s)))

    def command(self,pose,velocity,target,now):
        p=self.array(pose,3);v=self.array(velocity,3);g=None if target is None else self.array(target,3);out=np.zeros(3)
        self.checked(self.lib.calibration_station_command(self.handle,self.ptr(p),self.ptr(v),None if g is None else self.ptr(g),now,self.ptr(out)))
        return out

    def process(self,command,steer,wheels,dt):
        c=self.array(command,3);s=self.array(steer,4);w=self.array(wheels,4);out=np.zeros(40)
        self.checked(self.lib.calibration_station_process(self.handle,self.ptr(c),self.ptr(s),self.ptr(w),dt,self.ptr(out)))
        return SimpleNamespace(steer_positions=out[3:7].copy(),wheel_velocities=out[7:11].copy(),
            steer_transition_state=('normal','braking','reorienting')[int(out[34])])

    def close(self):
        if self.handle:self.lib.calibration_station_destroy(self.handle);self.handle=None
