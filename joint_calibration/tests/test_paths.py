import importlib
from pathlib import Path
from eno_calibration.paths import project_root,navigation_root,output_root,calibration_root


def test_package_is_local_and_shared_dependencies_are_siblings():
    for name in ('eno_calibration.application','eno_calibration.solver',
                 'eno_calibration.adapters.sdkpy.motion'):
        assert Path(importlib.import_module(name).__file__).is_relative_to(calibration_root())
    for name in ('eno_sdkpy.session','eno_sdkpy.cameras','eno_runtime.data_service',
                 'eno_mujoco.stereo_camera','eno_web.network'):
        assert Path(importlib.import_module(name).__file__).is_relative_to(navigation_root())
    assert output_root().is_relative_to(project_root()/'output')


def test_navigation_override_is_explicit(monkeypatch,tmp_path):
    monkeypatch.setenv('ENO_NAVIGATION_ROOT',str(tmp_path/'renamed'))
    assert navigation_root()==tmp_path/'renamed'
