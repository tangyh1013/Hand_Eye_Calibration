"""Read and archive the forward head stereo module's factory calibration."""
import argparse
from binascii import crc_hqx
from dataclasses import asdict
from datetime import datetime, timezone
from hashlib import sha256
import json
from pathlib import Path
import struct

from scipy.spatial.transform import Rotation

from ...geometry import make_transform
from ...paths import output_root
from ...storage import write_json

CAMERAS = ('head_forward_left', 'head_forward_right')
MODE = dict(width=1632, height=1264, fps=60)
MODEL = 'EnoS1'
FORMAT = 'head_front_factory_eeprom_v1'
EEPROM_SIZE = 0xCE
CRC_OFFSET = 0xCC
SERIAL_OFFSET = 0x05
LEFT_OFFSET = 0x28
RIGHT_OFFSET = 0x6C
POSE_OFFSET = 0xB0
INTRINSICS = (
    'fx', 'fy', 'cx', 'cy', 'k1', 'k2', 'k3', 'xi', 'k5', 'k6', 'p1', 'p2',
    'width', 'height', 'rms_mean', 'rms_max', 'coverage',
)


def _intrinsics(image, offset):
    from stark_sdk_py.media import CameraIntrinsics

    values = dict(zip(INTRINSICS, struct.unpack_from('<17f', image, offset), strict=True))
    for key in ('width', 'height'):
        pixels = values[key]
        if not pixels.is_integer() or pixels <= 0:
            raise ValueError(f'Invalid EEPROM image {key}: {pixels}')
        values[key] = int(pixels)
    return CameraIntrinsics(**values)


def decode_eeprom(image, *, allow_crc_mismatch=False):
    from stark_sdk_py.media.calibration import StereoCalibration

    if len(image) != EEPROM_SIZE:
        raise ValueError(f'Expected {EEPROM_SIZE} EEPROM bytes, got {len(image)}')
    if image[:2] != b'\xa5\x5a':
        raise ValueError('Invalid EEPROM SOF')
    stored = struct.unpack_from('<H', image, CRC_OFFSET)[0]
    calculated = crc_hqx(image[SERIAL_OFFSET:CRC_OFFSET], 0xFFFF)
    matches = stored == calculated
    if not matches and not allow_crc_mismatch:
        raise ValueError(f'EEPROM CRC {stored:#06x} does not match {calculated:#06x}')

    serial = image[SERIAL_OFFSET:LEFT_OFFSET].split(b'\0', 1)[0].decode('ascii')
    qx, qy, qz, qw, tx, ty, tz = struct.unpack_from('<7f', image, POSE_OFFSET)
    stereo = StereoCalibration(
        serial=serial,
        left=_intrinsics(image, LEFT_OFFSET),
        right=_intrinsics(image, RIGHT_OFFSET),
        quat_wxyz=(qw, qx, qy, qz),
        translation_m=(tx / 1000., ty / 1000., tz / 1000.),
    )
    return stereo, dict(stored=stored, calculated=calculated, matches=matches)


def discover():
    from stark_sdk_py.media import CameraSet

    cameras = CameraSet.from_dict({'cameras': [dict(id=name, **MODE) for name in CAMERAS]}, MODEL)
    sensors = {item.stream_id: item.sensor_id for item in cameras.argus_configs()}
    if sensors.keys() != set(CAMERAS) or len(set(sensors.values())) != 2:
        raise ValueError('无法绑定头部前左和前右为两个独立传感器')
    return cameras, sensors


def _binding(sensors):
    machine = Path('/etc/machine-id').read_bytes().strip()
    if not machine:
        raise ValueError('Empty machine identifier')
    return dict(machine_sha256=sha256(machine).hexdigest(), sensor_ids=sensors, mode=MODE)


def factory_path():
    return output_root() / 'intrinsics_cache' / 'head_front.json'


def load_saved_factory(sensors):
    path = factory_path()
    if not path.is_file():
        return None
    result = json.loads(path.read_text())
    if result['format'] != FORMAT or result['binding'] != _binding(sensors):
        raise ValueError(f'头部前双目参数与本机相机绑定不一致：{path}')
    return result


def read_factory(*, allow_crc_mismatch=False):
    cameras, sensors = discover()
    by_sensor = {}
    evidence = {}
    for name in CAMERAS:
        sensor = sensors[name]
        device = Path(f'/dev/og02c_eeprom{sensor}')
        with device.open('rb') as stream:
            image = stream.read(EEPROM_SIZE)
        try:
            by_sensor[name], crc = decode_eeprom(image, allow_crc_mismatch=allow_crc_mismatch)
        except ValueError as exc:
            raise ValueError(f'{name} ({device}): {exc}') from exc
        evidence[name] = dict(sensor_id=sensor, device=str(device), crc=crc,
                              raw_sha256=sha256(image).hexdigest())
    left, right = CAMERAS
    stereo = by_sensor[left]
    if stereo != by_sensor[right]:
        raise ValueError('两个头部前向 EEPROM 返回的双目标定内容不一致')

    native = {left: stereo.camera('left'), right: stereo.camera('right')}
    frame = cameras.frame_calibrations(native)
    parameters = {}
    for name in CAMERAS:
        intr = frame[name].intrinsics
        parameters[name] = dict(
            model='mei', image_size=[intr.width, intr.height],
            K=[[intr.fx, 0., intr.cx], [0., intr.fy, intr.cy], [0., 0., 1.]],
            D=[intr.k1, intr.k2, intr.p1, intr.p2], D_order=['k1', 'k2', 'p1', 'p2'],
            xi=intr.xi, native=asdict(native[name]), frame=asdict(frame[name]),
            **evidence[name],
        )
    quat = stereo.quat_wxyz
    rotation = Rotation.from_quat((*quat[1:], quat[0])).as_matrix()
    return dict(
        format=FORMAT, created_utc=datetime.now(timezone.utc).isoformat(), binding=_binding(sensors),
        crc_mismatch_allowed=allow_crc_mismatch,
        all_crc_match=all(item['crc']['matches'] for item in evidence.values()),
        serial=stereo.serial, cameras=parameters,
        stereo=dict(reference_camera=left, right_camera=right, quat_wxyz=quat,
                    translation_m=stereo.translation_m,
                    baseline_mm=1000. * sum(t * t for t in stereo.translation_m) ** .5,
                    T_left_from_right=make_transform(rotation, stereo.translation_m).tolist()),
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--allow-crc-mismatch', action='store_true')
    parser.add_argument('--output', type=Path, default=factory_path())
    args = parser.parse_args()
    data = read_factory(allow_crc_mismatch=args.allow_crc_mismatch)
    write_json(args.output, data)
    print(json.dumps(dict(path=str(args.output), sensor_ids=data['binding']['sensor_ids'],
                          crc={n: record['crc'] for n, record in data['cameras'].items()},
                          baseline_mm=data['stereo']['baseline_mm']), ensure_ascii=False, indent=2))


if __name__ == '__main__':
    main()
