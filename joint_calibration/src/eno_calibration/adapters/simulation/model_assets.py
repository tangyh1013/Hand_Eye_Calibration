"""Legacy frozen-asset importer; current previews use generated_scene instead."""
import hashlib
import json
import os
from pathlib import Path
import shutil
import tarfile
import tempfile
from ...paths import navigation_root


def manifest(assets):
    data = json.loads((Path(assets)/'model_manifest.json').read_text())
    if data.get('schema') != 1:
        raise ValueError('Unsupported calibration model manifest')
    return data['models']


def cache_root():
    explicit = os.environ.get('ENO_CALIBRATION_MODEL_CACHE')
    return Path(explicit).expanduser() if explicit else Path(os.environ.get('XDG_CACHE_HOME', str(Path.home()/'.cache')))/'eno-navigation/calibration-models'


def verified(path, spec):
    path = Path(path)
    if not path.is_file() or path.stat().st_size != spec['bytes']:
        return False
    digest = hashlib.sha256()
    with path.open('rb') as stream:
        for chunk in iter(lambda: stream.read(1024*1024), b''):
            digest.update(chunk)
    return digest.hexdigest() == spec['sha256']


def resolve_model(assets, group, variant, *, cache=None):
    assets = Path(assets)
    key = f'{group}/{variant}/inspection_model.mjb'
    spec = manifest(assets)[key]
    # Portable simulation bundles may include the exact asset beside their manifest.
    bundled = assets/key
    if bundled.exists():
        if not verified(bundled, spec):
            raise ValueError(f'Calibration model checksum mismatch: {bundled}')
        return bundled.resolve()
    path = (Path(cache) if cache is not None else cache_root())/(spec['sha256']+'.mjb')
    if path.exists():
        if not verified(path, spec):
            raise ValueError(f'Calibration model cache is corrupt: {path}')
        return path.resolve()
    helper=navigation_root()/'camera_calibration/tools/prepare_models.py'
    raise FileNotFoundError('Legacy calibration model missing: '+key+
        f'. Import the external model package with: python3 {helper} --source /path/to/calibration-models-v1.tar.gz')


def install_models(assets, source, *, cache=None):
    """Import only named manifest members; never extract arbitrary archive paths."""
    source = Path(source)
    destination = Path(cache) if cache is not None else cache_root()
    destination.mkdir(parents=True, exist_ok=True)
    archive = tarfile.open(source, 'r:*') if source.is_file() else None
    installed = []
    try:
        for key, spec in manifest(assets).items():
            target = destination/(spec['sha256']+'.mjb')
            if verified(target, spec):
                installed.append(target)
                continue
            if archive:
                member = archive.getmember(key)
                if not member.isfile():
                    raise ValueError('Model package member is not a regular file: '+key)
                stream = archive.extractfile(member)
            else:
                stream = (source/key).open('rb')
            temporary = None
            try:
                with stream, tempfile.NamedTemporaryFile(dir=destination, prefix='.model-', delete=False) as output:
                    temporary = Path(output.name)
                    shutil.copyfileobj(stream, output, 1024*1024)
                if not verified(temporary, spec):
                    raise ValueError('Calibration model package checksum mismatch: '+key)
                temporary.replace(target)
                installed.append(target)
            finally:
                if temporary is not None:
                    temporary.unlink(missing_ok=True)
    finally:
        if archive is not None:
            archive.close()
    return installed
