import hashlib
import io
import json
from pathlib import Path
import tarfile
import pytest
from eno_calibration.adapters.simulation.model_assets import install_models, resolve_model

def fixture(tmp_path):
    assets=tmp_path/'assets';assets.mkdir()
    source=tmp_path/'source';key='front/checkerboard/inspection_model.mjb';payload=b'pinned-model-fixture'
    (source/key).parent.mkdir(parents=True);(source/key).write_bytes(payload)
    spec={'sha256':hashlib.sha256(payload).hexdigest(),'bytes':len(payload)}
    (assets/'model_manifest.json').write_text(json.dumps({'schema':1,'models':{key:spec}}))
    return assets,source,key,payload

def test_missing_import_and_reuse(tmp_path):
    assets,source,key,payload=fixture(tmp_path);cache=tmp_path/'cache'
    with pytest.raises(FileNotFoundError,match='prepare_models'):resolve_model(assets,'front','checkerboard',cache=cache)
    [path]=install_models(assets,source,cache=cache)
    assert resolve_model(assets,'front','checkerboard',cache=cache).read_bytes()==payload
    (source/key).unlink()
    assert install_models(assets,source,cache=cache)==[path]

def test_corrupt_input_does_not_publish(tmp_path):
    assets,source,key,payload=fixture(tmp_path);cache=tmp_path/'cache'
    (source/key).write_bytes(b'x'*len(payload))
    with pytest.raises(ValueError,match='checksum'):install_models(assets,source,cache=cache)
    assert list(cache.iterdir())==[]

def test_archive_only_imports_named_regular_members(tmp_path):
    assets,source,key,payload=fixture(tmp_path);package=tmp_path/'models.tar.gz'
    with tarfile.open(package,'w:gz') as tar:
        tar.add(source/key,arcname=key)
        item=tarfile.TarInfo('../unexpected');item.size=4;tar.addfile(item,io.BytesIO(b'nope'))
    [path]=install_models(assets,package,cache=tmp_path/'cache')
    assert path.read_bytes()==payload
    assert not (tmp_path/'unexpected').exists()

def test_bundled_and_cached_corruption_rejected(tmp_path):
    assets,source,key,payload=fixture(tmp_path);cache=tmp_path/'cache'
    [path]=install_models(assets,source,cache=cache);path.write_bytes(b'x'*len(payload))
    with pytest.raises(ValueError,match='corrupt'):resolve_model(assets,'front','checkerboard',cache=cache)
    (assets/key).parent.mkdir(parents=True);(assets/key).write_bytes(payload)
    assert resolve_model(assets,'front','checkerboard',cache=cache)==(assets/key).resolve()
    (assets/key).write_bytes(b'x'*len(payload))
    with pytest.raises(ValueError,match='checksum'):resolve_model(assets,'front','checkerboard',cache=cache)
