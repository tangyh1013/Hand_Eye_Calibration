"""One selected four-camera session, from preview to atomic export."""
from datetime import datetime
import json
import math
from pathlib import Path
import threading
import time
import traceback
import uuid

from .export import acceptance_policy, config_for, write_configs
from .geometry import stereo_baselines_mm
from .storage import write_json
from .live_preview import LivePreview
from .retention import finish_session

LABELS = {
    'chassis_front_left': '底盘前左', 'chassis_front_right': '底盘前右',
    'head_front_left': '头部前左', 'head_front_right': '头部前右',
    'chassis_left': '底盘后左', 'chassis_right': '底盘后右',
    'head_rear_left': '头部后左', 'head_rear_right': '头部后右',
}
TERMINAL = {'complete', 'discarded', 'cancelled', 'error'}
START_CHECKS = ('standstill', 'exposure')
START_CHECK_MAX_AGE_S = 1.


def fit_metrics(fit, names):
    def rms(value):
        return value if isinstance(value, (int, float)) and math.isfinite(value) else None

    return {
        split: dict(all_px=rms(fit[split]['rms_px']), per_camera_px={
            name: rms(fit[split]['per_camera'].get(name, {}).get('rms_px')) for name in names
        })
        for split in ('train', 'validation')
    }


class Session:
    def __init__(self, backend, solver, config, *, root, output, clock=time.monotonic, start_station=None):
        group = backend.spec.group
        self.backend = backend
        self.solver = solver
        self.output = Path(output)
        self.spec = backend.spec
        if group not in ('front', 'rear'):
            raise ValueError('Unknown camera group')
        self.group = group
        self.clock = clock
        self.config = dict(config)
        self.start_station = dict(start_station) if start_station is not None else None
        self.directory = Path(root)/(datetime.now().strftime('%Y%m%d-%H%M%S')+'-'+group+'-'+uuid.uuid4().hex[:6])
        self.directory.mkdir(parents=True)
        self.published = self.directory/'preview'
        self.published.mkdir()
        self.preview_store = LivePreview(self.published,(*self.spec.names,*(('scene',) if self.spec.simulation_only else ())))
        self._last_frame = {}
        self.lock = threading.RLock()
        self.start_event = threading.Event()
        self.cancel_event = threading.Event()
        self.review_event = threading.Event()
        self.state = 'starting'
        self.error = None
        self.result = None
        self._pending_config = None
        self.process = None
        self.thread = None
        self.names = list(self.spec.names)
        self._save()

    def _save(self):
        target = self.directory/'session.json'
        temporary = target.with_suffix('.tmp')
        temporary.write_text(json.dumps(dict(group=self.group, state=self.state, error=self.error,
                                            result=self.result, simulation_only=self.spec.simulation_only), ensure_ascii=False, indent=2))
        temporary.replace(target)

    def _set(self, state, error=None):
        with self.lock:
            self.state, self.error = state, error
            self._save()

    def frame(self):
        frame=self.preview_store.frame()
        if frame:self._last_frame=frame
        return self._last_frame

    def image(self, name):
        if name not in self.names and not (self.spec.simulation_only and name=='scene'):
            raise ValueError('Camera outside selected group')
        return self.preview_store.image(name)

    def wait_image(self,name,previous,timeout=.5):
        if name not in self.preview_store.names:raise ValueError('Camera outside selected group')
        return self.preview_store.wait_image(name,previous,timeout)

    def configuration(self):
        with self.lock:
            if self.state != 'complete':
                raise ValueError('本次标定配置尚未保存')
            name = self.result['filename']
            return name, (self.directory/'config'/name).read_bytes()

    def _resolve_review(self, state):
        self._pending_config = None
        try:
            self._set(state)
        finally:
            self.review_event.set()

    def save_result(self):
        with self.lock:
            if self.state == 'complete':
                return
            if self.state != 'review':
                raise ValueError('当前没有待确认的标定结果')
            if self._pending_config is None:
                raise ValueError(self.result['quality_error'])
            config = {self.group: self._pending_config}
            session_config = self.directory/'config'
            write_configs(config, session_config)
            try:
                write_configs(config, self.output)
            except OSError:
                (session_config/self.result['filename']).unlink(missing_ok=True)
                raise
            self._resolve_review('complete')

    def discard_result(self):
        with self.lock:
            if self.state == 'discarded':
                return
            if self.state != 'review':
                raise ValueError('当前没有待确认的标定结果')
            self._resolve_review('discarded')

    def snapshot(self):
        with self.lock:
            frame = self.frame()
            now = self.clock()
            age = None if 'timestamp' not in frame else max(0., now-frame['timestamp'])
            fresh = age is not None and age <= self.config['freshness_seconds']
            cameras = frame.get('cameras', {})
            four_ready = set(cameras) == set(self.names) and all(c.get('detected') and
                (self.spec.alignment_before_capture or c.get('in_guide')) for c in cameras.values())
            ready = bool(self.state == 'preview' and fresh and four_ready and frame.get('placement_ready'))
            start_checks = None
            start_check_stage = None
            if self.spec.requires_start_checks:
                status = self.preview_store.metadata('start_checks')
                recent = 0 <= now-status.get('timestamp', -float('inf')) <= START_CHECK_MAX_AGE_S
                checks = status.get('checks', {}) if recent else {}
                start_checks = {name: checks.get(name, dict(passed=False, reason='等待新的预检反馈'))
                                for name in START_CHECKS}
                start_check_stage = status.get('stage') if recent else None
                ready = ready and all(item['passed'] for item in start_checks.values())
            motion=self.preview_store.metadata('motion')
            scene=self.preview_store.metadata('scene') if self.spec.simulation_only else {}
            placement_guide = None
            if self.state == 'preview' and not self.spec.simulation_only and 'guide_bounds' in self.config:
                placement_guide = dict(bounds=self.config['guide_bounds'], station=self.start_station)
            return dict(placement_guide=placement_guide,video=self.preview_store.metadata('video'),scene_view=scene,motion_phase=motion.get('phase') if self.state=='capturing' else None,group=self.group, group_label='前向四目' if self.group=='front' else '后向四目',
                        simulation_only=self.spec.simulation_only, alignment_before_capture=self.spec.alignment_before_capture, state=self.state, error=self.error, ready=ready,
                        cameras=[dict(id=n, label=LABELS[n], **frame.get('cameras', {}).get(n, {})) for n in self.names],
                        frame_age_seconds=age, fresh=fresh, sequence=frame.get('sequence', 0),
                        captured=frame.get('captured', 0), total=self.spec.total,
                        stable_frames=frame.get('stable_frames', 0), alignment_check=frame.get('alignment_check'),
                        start_checks=start_checks, start_check_stage=start_check_stage,
                        frame_read_timing=frame.get('frame_read_timing'), result=self.result,
                        session_id=self.directory.name,server_time=time.monotonic(),
                        manual=self.process.manual_status() if self.state=='preview' and hasattr(self.process,'manual_status') else dict(available=False,ready=False))

    def manual_command(self,message=None):
        with self.lock:
            if self.state!='preview' or not hasattr(self.process,'enable_manual'):
                raise ValueError('键盘遥控仅在真机标定预览阶段可用')
            if message is None:self.process.enable_manual()
            else:return self.process.manual_command(message)

    def request_start(self):
        with self.lock:
            snapshot = self.snapshot()
            if not snapshot['ready']:
                check = snapshot['alignment_check']
                if snapshot['fresh'] and check and not check['passed']:
                    raise ValueError('起点预检：'+check['reason'])
                for check in (snapshot['start_checks'] or {}).values():
                    if not check['passed']:
                        raise ValueError('起点预检：'+check['reason'])
                raise ValueError('请等待四路新画面中完整棋盘连续可见' if self.spec.alignment_before_capture else '请等待四路新画面中的完整标定板稳定进入引导框')
            self.state = 'capturing'
            self._save()
            self.start_event.set()

    def cancel(self):
        with self.lock:
            if self.state in TERMINAL:
                return
            if self.state == 'review':
                self.discard_result()
                return
            self.state = 'cancelling'
            self._save()
            self.cancel_event.set()
            self.start_event.set()

    def _stop_process(self):
        if self.process is not None:
            self.process.stop()
        self.process = None

    def _wait(self):
        while self.process.poll() is None:
            if self.cancel_event.wait(.1):
                self._stop_process()
                return False
        if self.process.poll() != 0:
            detail=self.directory/'dataset/error.json'
            reason=json.loads(detail.read_text()).get('error') if detail.exists() else '处理进程异常退出'
            raise RuntimeError(str(reason)+'；已采集的求解数据保留')
        return not self.cancel_event.is_set()

    def _run(self):
        try:
            self.process = self.backend.preview(self.directory, self.published)
            if self.cancel_event.is_set():
                return
            self._set('preview')
            while not self.start_event.wait(.1):
                if self.process.poll() is not None:
                    if hasattr(self.process, 'start_capture'):
                        self._wait()  # Preserve setup errors saved by the combined worker.
                    raise RuntimeError('预览进程已停止')
            if self.cancel_event.is_set():
                return
            if hasattr(self.process, 'start_capture'):
                self.process.retire_manual()
                with self.lock:
                    if self.cancel_event.is_set():
                        return
                    dataset = self.process.start_capture()
            else:
                self._stop_process()
                if self.cancel_event.is_set():
                    return
                self.preview_store.clear()
                self._last_frame={}
                self.process, dataset = self.backend.capture(self.directory, self.published)
            if not self._wait():
                return
            self._stop_process()  # Verify SDK shutdown receipt before releasing runtime files.
            observations = json.loads((dataset/'observations.json').read_text())
            if not observations['complete'] or len(observations['frames']) != self.spec.total:
                missing = observations.get('missing_planned_ids')
                if missing:
                    count = len(observations['frames'])
                    raise RuntimeError(f'所有站位已执行，实际采集 {count}/{self.spec.total}，'
                                       f'仍缺 {len(missing)} 个姿态。数据保存在本次会话')
                raise RuntimeError('本次采集不完整，保留数据但不输出标定配置')
            if self.cancel_event.is_set():
                return
            self._set('fitting')
            self.process = self.solver.start(dataset, self.directory/'fit', self.directory/'fit.log')
            if not self._wait():
                return
            self._stop_process()
            fit_path = self.directory/'fit/calibration.json'
            fit = json.loads(fit_path.read_text())
            quality_error = None
            try:
                config = config_for(self.group, fit_path=fit_path, nominal_path=dataset/'nominal.json',
                                    simulation_only=self.spec.simulation_only)
            except ValueError as exc:
                config = None
                quality_error = str(exc)
            if config is not None:
                config['source']['session_id'] = self.directory.name
                if not self.spec.simulation_only:
                    hardware = json.loads((dataset/'hardware.json').read_text())
                    config['acquisition'] = dict(camera_ids=hardware['camera_ids'], intrinsics=hardware['intrinsics'],
                        intrinsics_status=hardware['intrinsics_status'], joint_clock_mapping=hardware['joint_clock_mapping'],
                        mode='automatic_stations_stationary_capture', odometry_used_in_fit=False)
            reprojection = fit_metrics(fit, self.names)
            baselines = stereo_baselines_mm([fit['camera_transforms'][n] for n in self.names])
            with self.lock:
                if self.cancel_event.is_set():
                    return
                self._pending_config = config
                self.result = dict(filename=self.group+'_calibration.json',
                                   reprojection_rms_px=reprojection['validation']['all_px'],
                                   reprojection=reprojection, stereo_baselines_mm=baselines,
                                   rms_limit_px=acceptance_policy()['max_reprojection_rms_px'],
                                   can_save=config is not None, quality_error=quality_error)
                self._set('review')
            self.review_event.wait()
        except Exception as exc:
            (self.directory/'error.log').write_text(traceback.format_exc())
            self._set('error', str(exc))
        finally:
            try:
                self._stop_process()
            except Exception as exc:
                cleanup_error = str(exc)
                if self.error and self.error != cleanup_error:
                    cleanup_error = f'{self.error}。{cleanup_error}'
                self._set('error',cleanup_error)
            with self.lock:
                if self.cancel_event.is_set() and self.state not in ('complete', 'error'):
                    self._set('cancelled')
            if self.process is None:
                self.frame()  # Keep UI counts in memory, not archived preview files.
                finish_session(self.directory, state=self.state)

    def start_preview(self):
        if self.thread is not None or self.state != 'starting':
            raise ValueError('Session already started or closed')
        self.preview_store.start()
        self.thread = threading.Thread(target=self._run, name='calibration-session', daemon=False)
        self.thread.start()

    def close(self):
        self.cancel()
        if self.thread is None and self.state == 'cancelling':
            self._set('cancelled')
        if self.thread is not None:
            self.thread.join(timeout=20)
            if self.thread.is_alive():
                raise RuntimeError('Calibration worker did not stop')
        if self.process is None:
            self.preview_store.close()
            finish_session(self.directory, state=self.state)
