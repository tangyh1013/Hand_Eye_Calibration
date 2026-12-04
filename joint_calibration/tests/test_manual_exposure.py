from types import SimpleNamespace
import time

import pytest
from stark_sdk_py.media import ArgusExposure


@pytest.mark.parametrize('last_age_us', [180_000, 600_000])
def test_independent_camera_frames_retain_per_camera_freshness(last_age_us):
    from eno_calibration.adapters.sdkpy.exposure import independent_frame_config
    from eno_sdkpy.cameras import CameraFrames

    config = dict(max_camera_skew_us=10_000, max_frame_age_s=.5)
    camera_config = independent_frame_config(config)
    names = ('a', 'b', 'c', 'd')
    queues = CameraFrames(names)
    realtime_us = time.time_ns()//1000
    stamps = [realtime_us-age for age in (5_000, 50_000, 90_000, last_age_us)]
    for name, stamp in zip(names, stamps):
        queues.put(None, SimpleNamespace(stream_id=name, timestamp_us=stamp))
    assert queues.bundle(max_skew_us=config['max_camera_skew_us'], max_age_s=.5, realtime_us=realtime_us) is None
    frames = queues.bundle(max_skew_us=camera_config['max_camera_skew_us'],
                           max_age_s=camera_config['max_frame_age_s'], realtime_us=realtime_us)
    if last_age_us < 500_000:
        assert [frames[name].timestamp_us for name in names] == stamps
    else:
        assert frames is None


@pytest.mark.parametrize('applied', [True, False])
def test_uses_each_sensors_preview_values_and_verifies_manual_readback(monkeypatch, applied):
    from eno_calibration.adapters.sdkpy import exposure

    camera_ids = {'base_left': 'chassis_left', 'base_right': 'chassis_right',
                  'head_left': 'head_backward_left', 'head_right': 'head_backward_right'}
    preview = {
        name: ArgusExposure(.008+.001*i, 2.+i, 1.25)
        for i, name in enumerate(camera_ids.values())
    }
    requested = {}
    now = [20.]
    monkeypatch.setattr(exposure, 'time', SimpleNamespace(
        monotonic=lambda: now[0], monotonic_ns=lambda: round(now[0]*1e9),
        sleep=lambda seconds: now.__setitem__(0, now[0]+seconds)))

    def get_exposure(name):
        record = preview[name]
        if applied and name in requested and now[0] >= 20.1:
            return ArgusExposure(record.exposure_s+.000008, record.analog_gain+.003, 1.)
        return record

    def set_manual_exposure(name, exposure_s, analog_gain):
        assert name not in requested
        requested[name] = (exposure_s, analog_gain)

    sdk = SimpleNamespace(get_exposure=get_exposure, set_manual_exposure=set_manual_exposure)
    if not applied:
        with pytest.raises(TimeoutError, match='曝光.*回读'):
            exposure.lock_exposure(sdk, camera_ids, cancelled=lambda:False)
        return

    result = exposure.lock_exposure(sdk, camera_ids, cancelled=lambda:False)
    assert requested == {n: (v.exposure_s, v.analog_gain) for n, v in preview.items()}
    assert result['mode'] == 'manual'
    assert result['verified_monotonic_ns'] >= 20_100_000_000
    for role, actual in result['cameras'].items():
        assert actual['sdk_id'] == camera_ids[role]
        assert actual['preview']['isp_digital_gain'] == 1.25
        assert actual['applied']['isp_digital_gain'] == 1.
