import json
from pathlib import Path
import numpy as np
import pytest
from eno_calibration.adapters.sdkpy.motion import MotionService, JointTrajectory
from eno_calibration.adapters.simulation.sampling_order import order_plan

ROOT=Path(__file__).resolve().parents[1]


def test_complete_targets_and_sdk_curve_bounds(tmp_path):
    with pytest.raises(ValueError,match='simulation'):
        MotionService(tmp_path,{},[],experimental_fast=True)
    for group in ('front','rear'):
        plan=json.loads((ROOT/'configs'/group/'plan.json').read_text())
        ordered=order_plan(plan)
        assert len(ordered)==96
        assert list(dict.fromkeys(x['board_id'] for x in ordered))==list(range(12))
        assert sorted(ordered,key=lambda x:x['id'])==sorted(plan,key=lambda x:x['id'])
        for station in dict.fromkeys(x['board_id'] for x in plan):
            assert next(x for x in ordered if x['board_id']==station)==next(x for x in plan if x['board_id']==station)
        def duration(rows):
            return sum(max(.3,1.875*max(abs(np.asarray(a['q_rad'])-b['q_rad']))/.8,(5.774*max(abs(np.asarray(a['q_rad'])-b['q_rad']))/1.6)**.5) for a,b in zip(rows,rows[1:]))
        if group=='rear':assert duration(ordered)<duration(plan)
        # Station order is separately verified; check the actual optimized scope.
        for station in dict.fromkeys(x['board_id'] for x in plan):
            assert duration([r for r in ordered if r['board_id']==station])<=duration([r for r in plan if r['board_id']==station])+1e-9
    m=MotionService(tmp_path,{},[],simulation=True,experimental_fast=True)
    for limits in ([3.11]*4,[.1,.2,.3,.4]):
        c=m.make_trajectory([0]*4,[.3,-.5,.2,.1],limits)
        qva=np.array([c.at(t) for t in np.linspace(0,c.duration,1001)])
        np.testing.assert_allclose(qva[0,0],[0]*4,atol=1e-15)
        np.testing.assert_allclose(qva[-1,0],[.3,-.5,.2,.1],atol=1e-15)
        assert np.all(np.max(abs(qva[:,1]),axis=0)<=np.minimum(limits,.8)+1e-10)
        assert np.max(abs(qva[:,2]))<=1.6+1e-9


def test_error_regression_uses_matched_pointwise_mm():
    from eno_calibration.adapters.simulation.evaluation import compare
    import copy
    a=dict(evaluation_q_rad=[[0.,0.,0.,0.]],optical_points_m=[[0.,0.,.3]],sample_ids=['held_out'],depths_m=[.3],point_errors_mm=[[[1.,3.]]],cameras={'camera':dict(mount_error=dict(translation_mm=1.))})
    b=copy.deepcopy(a);b['point_errors_mm']=[[[3.1,1.]]]
    assert not compare(a,b)['within_2mm'] # aggregate maxima alone would hide this regression
    b['point_errors_mm']=[[[3.,1.]]]
    assert compare(a,b)['within_2mm']
    b['sample_ids']=['other']
    with pytest.raises(ValueError):compare(a,b)


def test_evaluation_reports_known_one_mm_translation(tmp_path):
    from eno_calibration.adapters.simulation.evaluation import evaluate
    import copy,shutil
    shutil.copy2(ROOT/'configs/front/nominal.json',tmp_path/'nominal.json')
    (tmp_path/'observations.json').write_text(json.dumps(dict(complete=True,physics_stepped=True,frames=[])))
    truth=json.loads((ROOT/'assets/simulation/front/checkerboard/dataset/truth.json').read_text())
    cameras=copy.deepcopy(truth['cameras'])
    for transform in cameras.values():transform[0][3]+=.001
    fit=dict(camera_transforms=cameras,joint_offsets_rad=[0.]*4,train=dict(rms_px=0.),validation=dict(rms_px=0.),jacobian_rank=62,parameter_count=62)
    (tmp_path/'fit').mkdir();(tmp_path/'fit/calibration.json').write_text(json.dumps(fit))
    result=evaluate(ROOT,tmp_path,'front')
    np.testing.assert_allclose(result['point_errors_mm'],1.,atol=1e-9)
    assert all(abs(c['mount_error']['translation_mm']-1.)<1e-9 for c in result['cameras'].values())
    assert result['stereo']['chassis']['truth_baseline_mm'] == 60.
    assert abs(result['stereo']['head']['baseline_error_mm']) < 1e-9
    (tmp_path/'observations.json').write_text(json.dumps(dict(complete=False,physics_stepped=True,frames=[])))
    with pytest.raises(ValueError,match='complete'):evaluate(ROOT,tmp_path,'front')
