from copy import deepcopy
import json
from pathlib import Path
import numpy as np
import pytest
from eno_calibration.adapters.sdkpy import intrinsics
from eno_calibration.rectification import BoardPose

ROOT=Path(__file__).resolve().parents[1]


@pytest.fixture
def factory(bound_group):
    from stark_sdk_py.media import CameraCalibration,CameraIntrinsics

    config=json.loads((ROOT/'configs'/bound_group/'hardware.json').read_text())
    loaded={}
    for i,n in enumerate(config['camera_ids'].values()):
        loaded[n]=CameraCalibration('module-'+str(i//2),CameraIntrinsics(
            fx=1300.+i*10,fy=1310.+i*10,cx=800.,cy=620.,
            k1=.01*i,k2=0.,k3=0.,xi=1.5,k5=0.,k6=0.,p1=0.,p2=0.,
            width=1632,height=1264,rms_mean=.2,rms_max=.5,coverage=.9))
    return config,loaded


def test_factory_intrinsics_replace_examples_per_camera(monkeypatch,tmp_path,factory):
    config,loaded=factory
    original=deepcopy(config)
    path=tmp_path/'front.json'
    monkeypatch.setattr(intrinsics.CameraSet,'load_argus_calibrations',lambda self:loaded)
    resolved,evidence=intrinsics.resolve(config,cache_path=path)
    assert config==original
    assert evidence['loaded_from']=='eeprom'
    matrices=[]
    for logical,physical in config['camera_ids'].items():
        c=resolved['intrinsics'][logical]
        assert c['K'][0][0]==loaded[physical].intrinsics.fx
        assert evidence['native'][physical]['serial']==loaded[physical].serial
        matrices.append(BoardPose(c).K)
    for k in matrices:np.testing.assert_array_equal(k,matrices[0])
    monkeypatch.setattr(intrinsics.CameraSet,'load_argus_calibrations',lambda self:pytest.fail('read EEPROM for valid cache'))
    cached,cached_evidence=intrinsics.resolve(config,cache_path=path)
    assert cached==resolved
    assert cached_evidence['loaded_from']=='cache'
    assert cached_evidence['native']==evidence['native']


def test_cache_recovers_from_tampering_or_capture_size_change(monkeypatch,tmp_path,factory):
    config,loaded=factory
    path=tmp_path/'front.json'
    reads=[]
    def read(_):
        reads.append(True)
        return loaded

    monkeypatch.setattr(intrinsics.CameraSet,'load_argus_calibrations',read)
    original,_=intrinsics.resolve(config,cache_path=path)
    cache=json.loads(path.read_text())
    logical=next(iter(config['camera_ids']))
    left=config['camera_ids'][logical]
    cache['native'][left]['intrinsics']['fx']+=10
    path.write_text(json.dumps(cache))
    restored,evidence=intrinsics.resolve(config,cache_path=path)
    assert evidence['loaded_from']=='eeprom'
    assert restored==original
    smaller=dict(config,width=config['width']//2)
    scaled,evidence=intrinsics.resolve(smaller,cache_path=path)
    expected=loaded[left].intrinsics.fx/2
    assert scaled['intrinsics'][logical]['K'][0][0]==expected
    assert evidence['loaded_from']=='eeprom'
    assert len(reads)==3


def test_concurrent_first_use_reads_eeprom_once(monkeypatch,tmp_path,factory):
    from concurrent.futures import ThreadPoolExecutor
    import time

    config,loaded=factory
    path=tmp_path/'front.json'
    reads=[]
    def read(_):
        reads.append(True)
        time.sleep(.05)
        return loaded

    monkeypatch.setattr(intrinsics.CameraSet,'load_argus_calibrations',read)
    def resolve(_):
        return intrinsics.resolve(config,cache_path=path)[1]['loaded_from']

    with ThreadPoolExecutor(max_workers=3) as pool:
        assert sorted(pool.map(resolve,range(3)))==['cache','cache','eeprom']
    assert len(reads)==1


def test_incomplete_eeprom_does_not_create_cache(monkeypatch,tmp_path,factory):
    config,_=factory
    path=tmp_path/'front.json'
    monkeypatch.setattr(intrinsics.CameraSet,'load_argus_calibrations',lambda self:{})
    with pytest.raises(ValueError,match='Missing factory'):
        intrinsics.resolve(config,cache_path=path)
    assert not path.exists()


def test_unbound_group_never_reads_eeprom(monkeypatch,tmp_path,factory):
    monkeypatch.setattr(intrinsics.CameraSet,'from_dict',lambda *a:pytest.fail('opened unbound camera'))
    config,_=factory
    config['camera_ids'][next(iter(config['camera_ids']))]=None
    with pytest.raises(ValueError,match='distinct physical'):
        intrinsics.resolve(config,cache_path=tmp_path/'unbound.json')


def test_bad_eeprom_stops_before_cameras_and_control(monkeypatch,tmp_path):
    from eno_calibration.adapters.sdkpy import capture_worker as worker
    def bad(config,*,cache_path):raise ValueError('calibration CRC mismatch')
    monkeypatch.setattr(worker,'resolve_intrinsics',bad)
    monkeypatch.setattr(worker,'SdkCameraGroup',lambda *a:pytest.fail('opened cameras'))
    monkeypatch.setattr(worker,'MotionService',lambda *a,**k:pytest.fail('opened control'))
    capture=worker.Capture(ROOT,'rear',tmp_path/'publish',tmp_path/'data')
    with pytest.raises(ValueError,match='CRC mismatch'):capture.run(tmp_path/'start_capture.json')
    assert json.loads((tmp_path/'data/shutdown.json').read_text())['closed'] is True
