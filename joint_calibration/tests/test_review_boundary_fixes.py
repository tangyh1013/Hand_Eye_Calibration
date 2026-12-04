import json
import shutil
from pathlib import Path
from unittest.mock import patch
import numpy as np
import pytest
from eno_calibration.adapters.sdkpy.capture_worker import Capture
from eno_calibration.retention import finish_session

ROOT=Path(__file__).resolve().parents[1]
def config(tmp_path):
    root=tmp_path/'root';shutil.copytree(ROOT/'configs',root/'configs')
    return root

def test_capture_persists_actual_rectified_intrinsics(tmp_path):
    root=config(tmp_path);p=root/'configs/front/hardware.json';value=json.loads(p.read_text())
    for intr in value['intrinsics'].values():intr['rectified_size']=[2048,1264]
    p.write_text(json.dumps(value))
    c=Capture(root,'front',tmp_path/'preview',tmp_path/'dataset')
    saved=json.loads((tmp_path/'dataset/nominal.json').read_text())
    assert saved['rectified_K'][0][2]==1023.5
    for camera in c.rectify.values():np.testing.assert_array_equal(saved['rectified_K'],camera.K)

def test_capture_rejects_mismatched_virtual_cameras(tmp_path):
    root=config(tmp_path);p=root/'configs/front/hardware.json';value=json.loads(p.read_text())
    camera = next(iter(value['intrinsics'].values()))
    width, height = camera.get('rectified_size', (camera['width'], camera['height']))
    camera['rectified_size'] = [width + 32, height]
    p.write_text(json.dumps(value))
    with pytest.raises(ValueError,match='identical rectified'):
        Capture(root,'front',tmp_path/'preview',tmp_path/'dataset')

def test_success_retains_deadline_and_shutdown_evidence(tmp_path):
    d=tmp_path/'dataset';d.mkdir()
    files={'deadline_diagnostics.json':{'events':[]},'shutdown.json':{'closed':True},'move_reports.json':[], 'move_final_status.json':{'success':True}}
    for name,data in files.items():(d/name).write_text(json.dumps(data))
    finish_session(tmp_path,state='complete')
    for name,data in files.items():assert json.loads((d/name).read_text())==data


def test_preflight_checks_runtime_not_removed_example(tmp_path,monkeypatch):
    from eno_calibration.adapters.sdkpy import preflight
    from stark_sdk_py.media.cameras import CameraSet
    monkeypatch.setattr(CameraSet,'argus_configs',lambda _:[])
    original=Path.is_file
    def present(path):
        if path.name=='sw1_replay_qpos_quintic_demo.py':return False
        if path.name=='libautodocking_api.so':return True
        return original(path)
    with patch.object(Path,'is_file',present):
        report=preflight.inspect(ROOT, 'front')
    assert not report['calibration_issues']
    def absent(path):
        return False if path.name=='libautodocking_api.so' else present(path)
    with patch.object(Path,'is_file',absent):
        report=preflight.inspect(ROOT,'front')
    assert any('MoveToPose' in x for x in report['calibration_issues'])
