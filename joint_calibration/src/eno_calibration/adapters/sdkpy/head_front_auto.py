"""Run the validated fixed-base waist replay with the forward stereo collector."""
import logging
import time

import numpy as np

from eno_sdkpy.clock import CameraClockBridge
from real.Head_Chassis_calibration.head_chassis_sim_to_real import write_inputs
from real.Head_Chassis_calibration.observer import FixedBodyObserver
from real.Head_Chassis_calibration.plan import CAPTURE_TOLERANCE
from real.Head_Chassis_calibration.runtime import execute
from real.common.replay import CaptureWriter

from ...storage import write_json
from .exposure import lock_exposure
from .head_front_capture import HeadFrontSession

LOGGER = logging.getLogger(__name__)


def frame_matches_pose(frame, pose, last_saved):
    if frame is None or frame['exposures'] is None or frame['feedback'] is None:
        return False
    feedback = frame['feedback']
    exposures = frame['exposures']
    return (
        min(exposures) >= pose['event_monotonic_ns']
        and all(abs(feedback['received_monotonic_ns'] - exposure) <= 200_000_000 for exposure in exposures)
        and all(item['detected'] for item in frame['details'].values())
        and all(now > saved for now, saved in zip(frame['stamps'], last_saved, strict=True))
        and np.max(np.abs(np.asarray(feedback['waist_rad']) - pose['desired_waist_q_rad'])) <= CAPTURE_TOLERANCE
        and np.max(np.abs(feedback['waist_rad_s'])) <= .03
    )


class AutoHeadFrontSession(HeadFrontSession):
    def __init__(self, root, sensors, factory, plan, *, sessions=None):
        self.plan = plan
        self.capture_total = plan.export()['capture_count']
        self.replay_active = False
        self.clock = CameraClockBridge()
        self.current_pose = None
        self.locked_after_ns = None
        self.exposure_warmup = None
        super().__init__(root, sensors, factory, sessions=sessions)
        self.manifest.update(capture='automatic_waist', planned_samples=self.capture_total,
                             placement=plan.board)
        self._save_manifest()

    def _after_preview_bundle(self, cameras):
        if self.locked_after_ns is not None or self.stop.is_set():
            return
        if not all(view['detected'] for view in self.latest['details'].values()):
            self.exposure_warmup = None
            return
        now = time.monotonic()
        if self.exposure_warmup is None:
            self.exposure_warmup = now
        if now - self.exposure_warmup < .5:
            return
        try:
            result = lock_exposure(cameras.group, self.camera_config['camera_ids'],
                                   cancelled=self.stop.is_set)
        except InterruptedError:
            if self.stop.is_set():
                return
            raise
        with self.lock:
            write_json(self.output / 'camera_exposure.json', result)
            self.manifest['camera_exposure'] = 'camera_exposure.json'
            self._save_manifest()
            self.locked_after_ns = result['verified_monotonic_ns']

    def _exposure_times(self, stamps):
        if self.locked_after_ns is None:
            return None
        try:
            self.clock.sample()
            exposures = tuple(self.clock.convert(value) for value in stamps)
            return exposures if min(exposures) > self.locked_after_ns else None
        except ValueError:
            return None

    def _can_save(self):
        return (super()._can_save() and self.latest['feedback'] is not None
                and self.latest['exposures'] is not None)

    def snapshot(self):
        with self.lock:
            return dict(super().snapshot(), automatic=True, total=self.capture_total,
                        current_pose=self.current_pose, exposure_locked=self.locked_after_ns is not None)

    def request_start(self):
        with self.lock:
            if not self._can_save():
                raise ValueError('等待左右完整棋盘、曝光和增益锁定及有效的腰部反馈')
            self._set('capturing')

    def run_pending(self):
        """The HTTP handler queues work and the server main thread owns Robot."""
        with self.lock:
            if self.state != 'capturing' or self.stop.is_set():
                return
            self.replay_active = True
        self._replay()

    def _capture_pose(self, pose):
        deadline = time.monotonic() + 7.
        with self.lock:
            self.current_pose = pose['id']
        while not self.stop.is_set():
            with self.lock:
                if frame_matches_pose(self.latest, pose, self.last_saved):
                    self._save_pair(self.latest, pose)
                    return
            if time.monotonic() >= deadline:
                raise TimeoutError(f'{pose["id"]} 停稳后未取得完整棋盘和腰部反馈')
            self.stop.wait(.04)
        raise InterruptedError('采集已停止')

    def _camera_finished(self):
        with self.lock:
            if not self.replay_active and self.state in ('starting', 'preview', 'capturing'):
                self._set('cancelled' if self.state == 'capturing' else 'complete')

    def _replay(self):
        observer = None
        writer = None
        state, error = 'complete', None
        try:
            observer = FixedBodyObserver(self.interface)
            initial = observer.wait_ready()
            plan = self.plan.from_observed_start(initial['waist_position_rad'])
            write_inputs(self.output, plan)
            writer = CaptureWriter(self.output, plan, process_capture=self._capture_pose)
            execute(plan, self.output, self.interface, writer, observer, cancelled=self.stop.is_set)
            if self.count != self.capture_total:
                raise RuntimeError('腰部轨迹已结束，双目样本数量不完整')
        except InterruptedError:
            state = 'cancelled'
        except KeyboardInterrupt:
            state = 'cancelled'
            raise
        except Exception as exc:
            LOGGER.exception('Automatic waist capture stopped')
            state, error = 'error', str(exc)
        finally:
            self.stop.set()
            for resource in (writer, observer):
                if resource is not None:
                    try:
                        resource.close()
                    except Exception as exc:
                        LOGGER.exception('Automatic waist capture cleanup failed')
                        if state != 'cancelled':
                            state, error = 'error', error or str(exc)
            with self.lock:
                self.replay_active = False
                if self.state != 'error':
                    self._set(state, error)
