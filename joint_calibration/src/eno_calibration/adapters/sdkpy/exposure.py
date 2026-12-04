"""Pin each Argus sensor to its own preview exposure for one capture session."""
from dataclasses import asdict
from math import isclose
import time


def independent_frame_config(config):
    """Use the SDK frame assembler with only its per-camera freshness limit."""
    # Individually fresh timestamps all lie in this age window. Their spread
    # cannot exceed its length, so the SDK chooses the latest frame of each sensor.
    return {**config, 'max_camera_skew_us': config['max_frame_age_s'] * 1e6}


def require_exposure_support():
    from stark_sdk_py.media.argus_camera import ArgusCameraGroup, load_stk_cam_lib

    methods = ('get_exposure', 'set_manual_exposure')
    missing = [name for name in methods if not callable(getattr(ArgusCameraGroup, name, None))]
    if missing:
        raise RuntimeError('SDK 缺少 ' + ', '.join(missing))
    lib = load_stk_cam_lib()
    symbols = ('stk_cam_get_exposure', 'stk_cam_get_isp_digital_gain', 'stk_cam_set_exposure')
    missing = [name for name in symbols if not hasattr(lib, name)]
    if missing:
        raise RuntimeError('libstk_cam 缺少 ' + ', '.join(missing))


def lock_exposure(group, camera_ids, *, cancelled):
    def check_cancel():
        if cancelled():
            raise InterruptedError('Calibration cancelled while locking camera exposure')

    def read(role):
        check_cancel()
        try:
            return group.get_exposure(camera_ids[role])
        except (OSError, RuntimeError, ValueError) as exc:
            raise RuntimeError(f'{role} 曝光和增益回读失败') from exc

    preview = {role: read(role) for role in camera_ids}
    for role, value in preview.items():
        check_cancel()
        try:
            group.set_manual_exposure(camera_ids[role], value.exposure_s, value.analog_gain)
        except (OSError, RuntimeError, ValueError) as exc:
            raise RuntimeError(f'{role} 切换手动曝光失败') from exc

    deadline = time.monotonic() + 5.
    # Allow frames from the updated requests to replace AE frames in the pipeline.
    time.sleep(.1)
    while True:
        applied = {role: read(role) for role in camera_ids}
        # The SDK sets ISP gain to unity. Allow sensor quantization on the other two fields.
        pending = [role for role, value in applied.items() if not (
            isclose(value.exposure_s, preview[role].exposure_s, rel_tol=.01, abs_tol=50e-6)
            and isclose(value.analog_gain, preview[role].analog_gain, rel_tol=.02, abs_tol=.02)
            and isclose(value.isp_digital_gain, 1., abs_tol=.001))]
        if not pending:
            check_cancel()
            return dict(mode='manual', verified_monotonic_ns=time.monotonic_ns(), cameras={
                role: dict(sdk_id=camera_ids[role], preview=asdict(preview[role]), applied=asdict(value))
                for role, value in applied.items()
            })
        if time.monotonic() >= deadline:
            raise TimeoutError('手动曝光和增益回读未达到设定值：' + '、'.join(pending))
        time.sleep(.05)
