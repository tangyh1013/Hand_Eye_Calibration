"""Manual pairs from the two forward head cameras for offline calibration."""
from datetime import datetime
import json
import logging
import os
from pathlib import Path
from tempfile import TemporaryDirectory
import threading
import time
from uuid import uuid4

import cv2

from ...checkerboard import SPEC, detect, grid_image_quality, object_points
from ...contracts import CaptureSpec
from ...live_preview import LivePreview
from ...paths import output_root
from ...storage import write_json
from .exposure import independent_frame_config
from .head_front_eeprom import CAMERAS, MODE, MODEL, discover, factory_path, load_saved_factory
from .standstill import FEEDBACK_MAX_AGE_NS, PreviewFeedback

LOGGER = logging.getLogger(__name__)
GROUP = 'head-front'
LABELS = dict(zip(CAMERAS, ('头部前左', '头部前右'), strict=True))
PREVIEW_PERIOD_S = .2
FRAME_TIMEOUT_S = 20.


def _feedback_at_read(feedback, read_ns):
    with feedback.lock:
        row = feedback.history[-1] if feedback.history else None
    if row is None or not 0 <= read_ns - row['host_ns'] <= FEEDBACK_MAX_AGE_NS:
        return None
    return dict(received_monotonic_ns=row['host_ns'], waist_rad=row['position'],
                waist_rad_s=row['velocity'], steering_rad=row['steer_position'],
                steering_rad_s=row['steer_velocity'], wheel_rad_s=row['wheel_velocity'])


class HeadFrontSession:
    group = GROUP
    names = CAMERAS
    spec = CaptureSpec(GROUP, CAMERAS, 0, False)

    def __init__(self, root, sensors, factory, *, sessions=None):
        self.config = json.loads((root / 'configs/web.json').read_text())
        front = json.loads((root / 'configs/front/hardware.json').read_text())
        self.interface = front['network_interface']
        self.camera_config = independent_frame_config(dict(
            **MODE, model=MODEL, camera_ids=dict(zip(CAMERAS, CAMERAS, strict=True)),
            max_frame_age_s=front['max_frame_age_s'],
        ))
        parent = Path(sessions) if sessions else output_root() / 'head_front'
        self.output = parent / f'{datetime.now():%Y%m%d-%H%M%S}-head-front-{uuid4().hex[:6]}'
        self.samples = self.output / 'samples'
        self.samples.mkdir(parents=True)
        self.preview_store = LivePreview(self.output, CAMERAS)
        self.lock = threading.RLock()
        self.stop = threading.Event()
        self.thread = None
        self.state, self.error = 'starting', None
        self.latest = None
        self.last_saved = (0, 0)
        self.count = 0
        self.manifest = dict(
            format='head_front_capture_v1', camera_ids=dict(zip(CAMERAS, CAMERAS, strict=True)),
            sensor_ids=sensors, camera_mode=MODE, board=SPEC, image_domain='native',
            timestamp_semantics='sensor_timestamp_us from SDK and host monotonic read timestamp',
            corner_object_points_m=object_points().tolist(),
            factory_intrinsics='factory_intrinsics.json' if factory is not None else None,
        )
        if factory is not None:
            write_json(self.output / 'factory_intrinsics.json', factory)
        self._save_manifest()

    def _save_manifest(self):
        write_json(self.output / 'dataset_manifest.json',
                   dict(self.manifest, state=self.state, samples=self.count, error=self.error))

    def _set(self, state, error=None):
        with self.lock:
            self.state, self.error = state, error
            self._save_manifest()

    def start_preview(self):
        self.thread = threading.Thread(target=self._run, name='head-front-cameras', daemon=True)
        self.thread.start()

    def _run(self):
        from eno_sdkpy.cameras import SdkCameraGroup

        sdk = Path(os.environ['SDK_ROOT'])
        try:
            with PreviewFeedback(self.interface, sdk) as feedback, SdkCameraGroup(self.camera_config) as cameras:
                self._set('preview')
                latest_read = time.monotonic()
                while not self.stop.is_set():
                    bundle = cameras.read_bundle()
                    if bundle is None:
                        if time.monotonic() - latest_read > FRAME_TIMEOUT_S:
                            raise TimeoutError('等待头部前双目画面超时')
                        self.stop.wait(.02)
                        continue
                    latest_read = time.monotonic()
                    read_ns = time.monotonic_ns()
                    self._publish(bundle, read_ns, _feedback_at_read(feedback, read_ns))
                    self._after_preview_bundle(cameras)
                    self.stop.wait(max(0., PREVIEW_PERIOD_S - (time.monotonic() - latest_read)))
        except Exception as exc:
            LOGGER.exception('Forward head stereo capture stopped')
            self._set('error', str(exc))
            self.stop.set()
        else:
            self._camera_finished()

    def _camera_finished(self):
        self._set('complete')

    def _after_preview_bundle(self, cameras):
        pass

    def _publish(self, bundle, read_ns, feedback):
        stamps = tuple(int(bundle.metadata['sensor_timestamp_us'][name]) for name in CAMERAS)
        exposures = self._exposure_times(stamps)
        details, previews = {}, {}
        for name in CAMERAS:
            image = bundle.images[name]
            if image.shape[:2] != (MODE['height'], MODE['width']):
                raise ValueError(f'{name} 未返回 1632×1264 原生画面')
            corners, detection = detect(cv2.cvtColor(image, cv2.COLOR_BGR2GRAY))
            quality = None if corners is None else grid_image_quality(corners, image.shape)
            details[name] = dict(
                detected=corners is not None, reason=detection['reason'], quality=quality,
                corner_pixels=None if corners is None else corners.tolist(),
            )
            preview = cv2.resize(image, (800, 620), interpolation=cv2.INTER_AREA)
            if corners is not None:
                scale = 800 / image.shape[1]
                cv2.drawChessboardCorners(preview, (11, 8), corners * scale, True)
            ok, jpeg = cv2.imencode('.jpg', preview, [cv2.IMWRITE_JPEG_QUALITY, 83])
            if not ok:
                raise RuntimeError(f'{name} 预览编码失败')
            previews[name] = jpeg.tobytes()
        with self.lock:
            self.latest = dict(images=bundle.images, stamps=stamps, read_ns=read_ns,
                               details=details, feedback=feedback, published=time.monotonic(),
                               exposures=exposures)
            self.preview_store.update('video', {}, previews)

    def _exposure_times(self, stamps):
        return None

    def _fresh(self):
        return self.latest is not None and time.monotonic() - self.latest['published'] <= self.config['freshness_seconds']

    def _can_save(self):
        return (self.state == 'preview' and not self.stop.is_set() and self._fresh()
                and all(item['detected'] for item in self.latest['details'].values())
                and all(now > saved for now, saved in zip(self.latest['stamps'], self.last_saved, strict=True)))

    def snapshot(self):
        with self.lock:
            details = self.latest['details'] if self.latest else {}
            return dict(
                group=self.group, state=self.state, error=self.error, ready=self._can_save(),
                fresh=self._fresh(), captured=self.count, output=str(self.output),
                session_id=self.output.name,
                cameras=[dict(id=name, label=LABELS[name], detected=details.get(name, {}).get('detected', False))
                         for name in CAMERAS],
            )

    def request_start(self):
        with self.lock:
            if not self._can_save():
                raise ValueError('请等待左右新画面均检测到完整棋盘')
            self._save_pair(self.latest)

    def _save_pair(self, frame, pose=None):
        with self.lock:
            sample_id = f'{self.count + 1:04d}'
            try:
                with TemporaryDirectory(prefix='.pair-', dir=self.samples) as temporary:
                    staging = Path(temporary) / sample_id
                    staging.mkdir()
                    cameras = {}
                    for name, stamp in zip(CAMERAS, frame['stamps'], strict=True):
                        filename = name + '.png'
                        if not cv2.imwrite(str(staging / filename), frame['images'][name]):
                            raise OSError(f'{name} 原生图片保存失败')
                        cameras[name] = dict(image=filename, sensor_timestamp_us=stamp, **frame['details'][name])
                    write_json(staging / 'sample.json', dict(
                        id=sample_id, read_monotonic_ns=frame['read_ns'], cameras=cameras,
                        exposure_span_ms=(max(frame['stamps']) - min(frame['stamps'])) / 1000.,
                        robot_feedback=frame['feedback'],
                        trajectory_pose=pose,
                        exposure_monotonic_ns=frame['exposures'],
                    ))
                    staging.rename(self.samples / sample_id)
                self.count += 1
                self.last_saved = frame['stamps']
                self._save_manifest()
            except (OSError, cv2.error) as exc:
                raise ValueError(f'保存图片失败：{exc}') from exc

    def manual_command(self, message=None):
        raise ValueError('请在当前页面使用「保存一组」')

    def image(self, name):
        return self.preview_store.image(name)

    def wait_image(self, name, previous, timeout=.5):
        return self.preview_store.wait_image(name, previous, timeout)

    def configuration(self):
        name = 'dataset_manifest.json'
        return name, (self.output / name).read_bytes()

    def cancel(self):
        self.stop.set()

    def close(self):
        self.cancel()
        if self.thread is not None:
            self.thread.join(timeout=15.)
            if self.thread.is_alive():
                raise RuntimeError('头部前双目相机关闭超时')
        self.preview_store.close()


def run(root, *, check=False, sessions=None, host=None, port=None, auto=False):
    _, sensors = discover()
    factory = load_saved_factory(sensors)
    plan = None
    if auto:
        from real.Head_Chassis_calibration.plan import prepare_plan
        from .exposure import require_exposure_support

        require_exposure_support()
        plan = prepare_plan()
    report = dict(
        group=GROUP, sensor_ids=sensors, camera_mode=MODE, capture='automatic_waist' if auto else 'manual_pairs',
        factory_intrinsics=str(factory_path()) if factory else None,
        factory_crc_matches=factory['all_crc_match'] if factory else None,
    )
    if plan is not None:
        report['capture_count'] = plan.export()['capture_count']
        report['board'] = plan.board
    print(json.dumps(report, ensure_ascii=False, indent=2), flush=True)
    if check:
        return report

    from ..web.server import serve

    if plan is None:
        session = HeadFrontSession(root, sensors, factory, sessions=sessions)
        serve(session, session.config, host=host, port=port)
    else:
        from .head_front_auto import AutoHeadFrontSession

        session = AutoHeadFrontSession(root, sensors, factory, plan, sessions=sessions)
        serve(session, session.config, host=host, port=port, run_pending=session.run_pending)
