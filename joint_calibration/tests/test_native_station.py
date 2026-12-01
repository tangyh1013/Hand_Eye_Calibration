"""Exercise the native ABI before opening DDS, including lifecycle boundaries."""
import json
import numpy as np
import pytest
from eno_calibration.adapters.sdkpy.motion import source_config
from eno_calibration.adapters.sdkpy.native_station import NativeStation
from stark_sdk_py.control.mobile_base_control.mobile_base_post_processor import MobileBasePostProcessConfig


def test_station_lifecycle_and_bounds(tmp_path):
    cfg=MobileBasePostProcessConfig.from_controller_config(json.loads(source_config().read_text())['controllers']['mobile_base'])
    native=NativeStation(tmp_path,cfg)
    try:
        native.reset(np.zeros(4))
        p=np.zeros(3);v=np.zeros(3);g=np.array([.4,.1,.1])
        np.testing.assert_array_equal(native.command(p,v,None,1.),0.)
        for i in range(300):
            c=native.command(p,v,g,2.+i*.01)
            assert np.linalg.norm(c[:2])<=.2+1e-9 and abs(c[2])<=1.+1e-9
            f=native.process(c,np.zeros(4),np.zeros(4),.01)
            assert np.isfinite(f.steer_positions).all()
            assert np.max(abs(f.steer_positions))<=np.deg2rad(cfg.steer_mechanical_limit_deg)
        assert np.linalg.norm(c)>0
        np.testing.assert_array_equal(native.command(p,v,None,6.),0.)
        native.reset(np.zeros(4))
        np.testing.assert_array_equal(native.command(p,v,g,7.),0.)
        with pytest.raises(RuntimeError,match='timeout'):native.command(p,v,g,100.)
        with pytest.raises(ValueError):native.command([np.nan,0,0],v,g,101.)
        with pytest.raises(RuntimeError,match='workspace'):native.command(p,v,[3.,0.,0.],102.)
    finally:native.close()
    native.close()


def test_wheel_adapter_matches_existing_native_driver(tmp_path):
    import ctypes as C
    from pathlib import Path
    cfg=MobileBasePostProcessConfig.from_controller_config(json.loads(source_config().read_text())['controllers']['mobile_base'])
    native=NativeStation(tmp_path,cfg,policy="cmu_joint")
    from eno_calibration.paths import navigation_root
    core=navigation_root()
    lib=C.CDLL(str(core/'adapters/sdkpy/build/libautodocking_api.so'))
    p=native.pointer
    lib.sdk_driver_create.argtypes=[C.c_char_p,C.c_char_p];lib.sdk_driver_create.restype=C.c_void_p
    lib.sdk_driver_select_mode.argtypes=[C.c_void_p,C.c_int,p]
    lib.sdk_driver_process.argtypes=[C.c_void_p,p,p,p,C.c_double,p]
    lib.sdk_driver_destroy.argtypes=[C.c_void_p]
    handle=lib.sdk_driver_create(str(core).encode(),str(tmp_path/'native_station_geometry.json').encode())
    assert handle
    try:
        s=np.zeros(4);w=np.zeros(4);native.reset(s)
        assert lib.sdk_driver_select_mode(handle,0,native.ptr(s))==0
        # Stay above the explicitly adapted zero-speed threshold; compare the
        # complete processor output sequence, including branch/state transitions.
        for i in range(100):
            c=np.array([.15,.08 if i<50 else -.08,.1]);dt=.05 if i==0 else .01
            f=native.process(c,s,w,dt);out=np.zeros(40)
            assert lib.sdk_driver_process(handle,native.ptr(c),native.ptr(s),native.ptr(w),dt,native.ptr(out))==0
            # The adapter intersects calibration's stricter acceleration limits.
            # Compare after acceleration transients, not claim whole-trace parity.
            if 20<=i<50 or i>=80:
                np.testing.assert_allclose(f.steer_positions,out[3:7],rtol=0,atol=1e-12)
                np.testing.assert_allclose(f.wheel_velocities,out[7:11],rtol=0,atol=1e-12)
            assert f.steer_transition_state==('normal','braking','reorienting')[int(out[34])]
            s=f.steer_positions.copy();w=f.wheel_velocities.copy()
    finally:
        native.close();lib.sdk_driver_destroy(handle)
