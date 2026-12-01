"""Resolve and cache CRC-checked camera intrinsics before opening control."""
from copy import deepcopy
from dataclasses import asdict
import fcntl
from hashlib import sha256
import json
import logging
from pathlib import Path

from stark_sdk_py.media import CameraCalibration, CameraIntrinsics, CameraSet

from ...paths import output_root
from ...storage import write_json


LOGGER = logging.getLogger(__name__)
CACHE_VERSION = 1


def cache_file(group):
    if group not in ('front', 'rear'):
        raise ValueError('Unknown camera group')
    return output_root() / 'intrinsics_cache' / (group + '.json')


def _native_calibrations(records):
    return {
        name: CameraCalibration(**{**record, 'intrinsics': CameraIntrinsics(**record['intrinsics'])})
        for name, record in records.items()
    }


def _cache_binding(config, cameras):
    machine = Path('/etc/machine-id').read_bytes().strip()
    if not machine:
        raise ValueError('Host machine ID is empty')
    return dict(
        machine=sha256(machine).hexdigest(),
        **{key: config[key] for key in ('model', 'camera_ids', 'width', 'height', 'fps')},
        sensor_modules={spec.id: spec.sensor_name for spec in cameras.specs},
    )


def _cache_digest(records):
    payload = json.dumps(records, sort_keys=True, separators=(',', ':'), allow_nan=False)
    return sha256(payload.encode()).hexdigest()


def _validate_native(native, ids):
    if native.keys() != ids:
        raise ValueError('Missing factory calibration for a requested camera')
    for name, calibration in native.items():
        intr = calibration.intrinsics
        if any(abs(getattr(intr, key)) > 1e-12 for key in ('k3', 'k5', 'k6')):
            raise ValueError(f'{name}: unsupported nonzero EEPROM k3/k5/k6')
        if intr.xi < 0:
            raise ValueError(f'{name}: invalid EEPROM Mei xi')


def _read_cache(path, binding, ids):
    try:
        cached = json.loads(path.read_text())
        if cached['version'] != CACHE_VERSION or cached['binding'] != binding:
            LOGGER.info('Camera intrinsics cache binding changed: %s', path)
            return None
        records = cached['native']
        if cached['native_sha256'] != _cache_digest(records):
            raise ValueError('Camera intrinsics cache checksum mismatch')
        native = _native_calibrations(records)
        _validate_native(native, ids)
        return native
    except FileNotFoundError:
        return None
    except (AttributeError, KeyError, TypeError, ValueError, OverflowError) as exc:
        LOGGER.warning('Replacing invalid camera intrinsics cache %s: %s', path, exc)
        return None


def _apply(config, sized):
    resolved = deepcopy(config)
    for logical, physical in config['camera_ids'].items():
        calibration = sized[physical]
        intr = calibration.intrinsics
        resolved['intrinsics'][logical].update(
            width=intr.width, height=intr.height, calibrated=True, model='mei',
            K=[[intr.fx, 0., intr.cx], [0., intr.fy, intr.cy], [0., 0., 1.]],
            D=[intr.k1, intr.k2, intr.p1, intr.p2], xi=intr.xi,
            source='eeprom', serial=calibration.serial,
        )
    resolved['intrinsics_source'] = 'eeprom'
    resolved['intrinsics_status'] = 'factory_eeprom_read_and_crc_verified'
    return resolved


def resolve(config, *, cache_path):
    """Use cached factory values for this binding, reading and validating EEPROM on a miss."""
    ids = list(config['camera_ids'].values())
    if len(ids) != 4 or any(not isinstance(name, str) or not name for name in ids) or len(set(ids)) != 4:
        raise ValueError('Four distinct physical camera IDs must be bound before EEPROM read')
    cameras = CameraSet.from_dict({'cameras': [
        dict(id=name, **{key: config[key] for key in ('width', 'height', 'fps')}) for name in ids
    ]}, config['model'])
    physical_ids = set(ids)
    if {spec.id for spec in cameras.specs} != physical_ids:
        raise ValueError('SDK catalog does not provide all requested physical cameras')

    cache_path = Path(cache_path)
    binding = _cache_binding(config, cameras)
    cache_path.parent.mkdir(parents=True, exist_ok=True)
    # Preflight and worker processes serialize first use. Atomic replacement keeps
    # a partial read or process exit from publishing an incomplete file.
    with cache_path.with_suffix('.lock').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        native = _read_cache(cache_path, binding, physical_ids)
        cache_hit = native is not None
        if not cache_hit:
            native = cameras.load_argus_calibrations()
            _validate_native(native, physical_ids)
        sized = cameras.frame_calibrations(native)
        if sized.keys() != physical_ids:
            raise ValueError('Missing factory calibration for a requested camera')
        resolved = _apply(config, sized)
        native_records = {name: asdict(value) for name, value in native.items()}
        if not cache_hit:
            write_json(cache_path, dict(version=CACHE_VERSION, binding=binding, native=native_records,
                                        native_sha256=_cache_digest(native_records)))

    evidence = dict(
        source='SDK CameraSet.load_argus_calibrations',
        loaded_from='cache' if cache_hit else 'eeprom',
        cache_file=str(cache_path),
        scaling='full-frame; sensor crop must be disabled',
        native=native_records,
        captured={name: asdict(value) for name, value in sized.items()},
        camera_ids=config['camera_ids'],
    )
    return resolved, evidence
