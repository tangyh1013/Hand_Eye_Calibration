from copy import deepcopy
import json
from pathlib import Path
import numpy as np
import pytest
from eno_calibration.adapters.sdkpy import intrinsics
from eno_calibration.rectification import BoardPose

ROOT=Path(__file__).resolve().parents[1]


def test_factory_intrinsics_replace_examples_per_camera(monkeypatch):
    from stark_sdk_py.media import CameraCalibration,CameraIntrinsics,CameraSet
    config=json.loads((ROOT/'configs/rear/hardware.json').read_text())
    original=deepcopy(config)
    loaded={}
    for i,n in enumerate(config['camera_ids'].values()):
        loaded[n]=CameraCalibration('module-'+str(i//2),CameraIntrinsics(
            fx=1300.+i*10,fy=1310.+i*10,cx=800.,cy=620.,
            k1=.01*i,k2=0.,k3=0.,xi=1.5,k5=0.,k6=0.,p1=0.,p2=0.,
            width=1632,height=1264,rms_mean=.2,rms_max=.5,coverage=.9))
    monkeypatch.setattr(CameraSet,'load_argus_calibrations',lambda self:loaded)
    resolved,evidence=intrinsics.resolve(config)
    assert config==original
    matrices=[]
    for logical,physical in config['camera_ids'].items():
        c=resolved['intrinsics'][logical]
        assert c['K'][0][0]==loaded[physical].intrinsics.fx
        assert evidence['native'][physical]['serial']==loaded[physical].serial
        matrices.append(BoardPose(c).K)
    for k in matrices:np.testing.assert_array_equal(k,matrices[0])
    monkeypatch.setattr(CameraSet,'load_argus_calibrations',lambda self:{})
    with pytest.raises(ValueError,match='Missing factory'):intrinsics.resolve(config)


def test_unbound_front_never_reads_eeprom(monkeypatch):
    monkeypatch.setattr(intrinsics.CameraSet,'from_dict',lambda *a:pytest.fail('opened unbound camera'))
    config=json.loads((ROOT/'configs/front/hardware.json').read_text())
    with pytest.raises(ValueError,match='distinct physical'):intrinsics.resolve(config)


def test_bad_eeprom_stops_before_cameras_and_control(monkeypatch,tmp_path):
    from eno_calibration.adapters.sdkpy import capture_worker as worker
    def bad(config):raise ValueError('calibration CRC mismatch')
    monkeypatch.setattr(worker,'resolve_intrinsics',bad)
    monkeypatch.setattr(worker,'SdkCameraGroup',lambda *a:pytest.fail('opened cameras'))
    monkeypatch.setattr(worker,'MotionService',lambda *a,**k:pytest.fail('opened control'))
    capture=worker.Capture(ROOT,'rear',tmp_path/'publish',tmp_path/'data')
    with pytest.raises(ValueError,match='CRC mismatch'):capture.run()
    assert json.loads((tmp_path/'data/shutdown.json').read_text())['closed'] is True
