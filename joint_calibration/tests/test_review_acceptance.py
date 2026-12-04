import copy
import json
from pathlib import Path
import numpy as np
import pytest
from eno_calibration.export import config_for
from eno_calibration.rectification import correct_rectified_rays
from eno_calibration.retention import finish_session

ROOT=Path(__file__).resolve().parents[1]

@pytest.mark.parametrize('group',['front','rear'])
def test_export_quality_contract_without_historical_logs(tmp_path,group):
    nominal=ROOT/f'configs/{group}/nominal.json'
    cameras=json.loads(nominal.read_text())['cameras']
    metric=dict(rms_px=.2,corners=100,minimum_depth_m=.4,
                per_camera={n:dict(rms_px=.2,corners=25) for n in cameras})
    # This boundary fixture tests acceptance, not estimator accuracy. Actual
    # image/fit regression is performed by the full MuJoCo optical run.
    fit=dict(success=True,jacobian_rank=98,parameter_count=98,
             active_bound_indices=[],camera_transforms=cameras,
             joint_offsets_rad=[0.,0.,0.,0.],train=copy.deepcopy(metric),validation=copy.deepcopy(metric))
    path=tmp_path/'fit.json'
    def run(data):
        path.write_text(json.dumps(data))
        return config_for(group,fit_path=path,nominal_path=nominal,simulation_only=True)
    assert run(fit)['acceptance']['status']=='passed'
    for error in (999.,float('nan'),-1.):
        bad=copy.deepcopy(fit);bad['validation']['rms_px']=error
        with pytest.raises(ValueError,match='quality'):run(bad)
    bad=copy.deepcopy(fit);next(iter(bad['validation']['per_camera'].values()))['rms_px']=999.
    with pytest.raises(ValueError,match='quality'):run(bad)
    bad=copy.deepcopy(fit);bad['validation']['per_camera'].pop(next(iter(bad['validation']['per_camera'])))
    with pytest.raises(ValueError,match='every camera'):run(bad)
    bad=copy.deepcopy(fit);bad['train']['minimum_depth_m']=-.1
    with pytest.raises(ValueError,match='depth'):run(bad)


def test_export_selected_corrections_with_kinematic_and_projection_models(tmp_path):
    nominal = ROOT/'configs/rear/nominal.json'
    cameras = json.loads(nominal.read_text())['cameras']
    metric = dict(rms_px=.2, corners=100, minimum_depth_m=.4,
                  per_camera={n: dict(rms_px=.2, corners=25) for n in cameras})
    fit = dict(success=True, jacobian_rank=10, parameter_count=10, active_bound_indices=[],
               camera_transforms=cameras, joint_offsets_rad=[0., .001, -.002, 0.],
               joint_scales=[.98, 1.02, 1., 1.01], optical_corrections={'head_rear_left': [.01, .02, .1, 0.]},
               train=metric, validation=metric)
    path = tmp_path/'fit.json'
    path.write_text(json.dumps(fit))
    result = config_for('rear', fit_path=path, nominal_path=nominal, simulation_only=False)
    assert result['schema_version'] == 2
    assert result['joint_scales'] == fit['joint_scales']
    assert result['rectified_projection']['coefficients_by_camera'] == fit['optical_corrections']


def test_asymmetric_projection_and_export_keep_radial_camera_compatible(tmp_path):
    nominal_path = ROOT/'configs/front/nominal.json'
    cameras = json.loads(nominal_path.read_text())['cameras']
    metric = dict(rms_px=.7, corners=40, minimum_depth_m=.4,
                  per_camera={n:dict(rms_px=.7,corners=10) for n in cameras})
    coefficients = [0.] * 16
    coefficients[1] = .02
    coefficients[7] = .04  # dx includes x^2*y.
    coefficients[11] = .03  # dy includes x*y.
    radial = [.01, .02, .03, .04]
    fit = dict(success=True, jacobian_rank=130, parameter_count=130, active_bound_indices=[],
               camera_transforms=cameras, joint_offsets_rad=[0.]*4, joint_scales=[1.]*4,
               optical_corrections={'chassis_front_left': coefficients, 'head_front_left': radial},
               train=metric, validation=metric)
    path = tmp_path/'fit.json'
    path.write_text(json.dumps(fit))
    config = config_for('front', fit_path=path, nominal_path=nominal_path, simulation_only=False)
    projection = config['rectified_projection']
    assert config['schema_version'] == 3
    assert projection['coefficient_order'][7] == 'dx_x2y'
    assert projection['coefficient_order'][11] == 'dy_xy'
    padded = projection['coefficients_by_camera']['head_front_left']
    assert padded == radial + [0.] * 12
    rays = np.array([[.5, -.2], [-.5, -.2]])
    expected = [[.5 - .04*.05, (-.2 - .03*.1)*1.02], [-.5 - .04*.05, (-.2 + .03*.1)*1.02]]
    np.testing.assert_allclose(correct_rectified_rays(rays, coefficients), expected)
    np.testing.assert_allclose(correct_rectified_rays(rays, padded), correct_rectified_rays(rays, radial))


@pytest.mark.parametrize('state',[None,'error','cancelled'])
def test_failed_and_unknown_session_keeps_evidence(tmp_path,state):
    files=['session.json','error.log','dataset/error.json','dataset/deadline_diagnostics.json','dataset/shutdown.json','fit/fit.log']
    for name in files:
        p=tmp_path/name;p.parent.mkdir(exist_ok=True,parents=True);p.write_text('original evidence')
    before={p.relative_to(tmp_path):p.read_bytes() for p in tmp_path.rglob('*') if p.is_file()}
    finish_session(tmp_path,state=state);finish_session(tmp_path,state=state)
    assert before=={p.relative_to(tmp_path):p.read_bytes() for p in tmp_path.rglob('*') if p.is_file()}
