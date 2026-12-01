import copy
import json
from pathlib import Path
from types import SimpleNamespace
import numpy as np
import pytest
from eno_calibration.frame_contract import resolve,station_id,validate_observation_domains
from eno_calibration.export import config_for
from eno_calibration.retention import nominal,observation
from eno_calibration.adapters.sdkpy.move_to_pose import MoveToPose

ROOT=Path(__file__).resolve().parents[1]
DOMAIN=dict(clock_id='device',odom_epoch=0,odom_frame='odom',base_frame='base_link')

@pytest.mark.parametrize('group',['front','rear'])
def test_export_only_installation_edges(tmp_path,group):
    n=json.loads((ROOT/'configs'/group/'nominal.json').read_text())
    contract=resolve(n);n['frame_contract']=contract
    fit=dict(success=True,jacobian_rank=62,parameter_count=62,active_bound_indices=[],
             joint_offsets_rad=[0,.01,-.02,0],camera_transforms=n['cameras'],
             train=metrics(n,.2),validation=metrics(n,.3),frame_contract=contract)
    f=tmp_path/'fit.json';nn=tmp_path/'nominal.json'
    f.write_text(json.dumps(fit));nn.write_text(json.dumps(n))
    out=config_for(group,fit_path=f,nominal_path=nn,simulation_only=True)
    assert len(out['static_transforms'])==4
    for e,(name,c) in zip(out['static_transforms'],out['cameras'].items()):
        assert e['parent']==c['parent'] and e['child']==contract['optical_frames'][name]
        assert e['kind']=='static' and e['parent'] in ('chassis_base','body_face')
        np.testing.assert_array_equal(e['parent_from_child'],c['parent_from_optical'])
    assert nominal(n)['frame_contract']==contract
    fit['frame_contract']['optimization_base_frame']='map';f.write_text(json.dumps(fit))
    with pytest.raises(ValueError,match='contracts differ'):config_for(group,fit_path=f,nominal_path=nn,simulation_only=True)

@pytest.mark.parametrize('bad',['parent','convention','duplicate','unknown_base'])
def test_reject_mislabelled_frames(bad):
    n=json.loads((ROOT/'configs/front/nominal.json').read_text());n['frame_contract']=resolve(n)
    if bad=='parent':n['camera_parents']['chassis_front_left']='waist_link1'
    elif bad=='convention':n['frame_contract']['transform_convention']='child_from_parent'
    elif bad=='duplicate':n['frame_contract']['optical_frames']['head_front_left']='chassis_front_left_optical'
    else:n['frame_contract']['optimization_base_frame']='base_link'
    with pytest.raises(ValueError):resolve(n)

def test_station_alias_and_domain_retention():
    f=dict(id='f',board_id=3,split='train',q_rad=[0]*4,cameras={},source_domain=DOMAIN)
    saved=observation(f);assert saved['station_id']==3 and saved['source_domain']==DOMAIN
    assert station_id(dict(station_id=4))==4
    with pytest.raises(ValueError):station_id(dict(station_id=2,board_id=3))
    assert validate_observation_domains([saved,saved])==DOMAIN
    assert validate_observation_domains([dict(id='legacy')])=='legacy_unspecified'
    for frames in [[saved,{}],[saved,dict(saved,source_domain=dict(DOMAIN,odom_epoch=1))]]:
        with pytest.raises(ValueError):validate_observation_domains(frames)

@pytest.mark.parametrize('key,value',[('clock_id','unix'),('odom_epoch',1),('odom_frame','map'),('base_frame','chassis_base')])
def test_motion_rejects_changed_domain_without_changing_binding(key,value):
    m=MoveToPose.__new__(MoveToPose);m.source_domain=None
    m.bind_source(SimpleNamespace(**DOMAIN))
    with pytest.raises(RuntimeError,match='source domain changed'):m.bind_source(SimpleNamespace(**dict(DOMAIN,**{key:value})))
    assert m.source_domain==DOMAIN


def metrics(nominal, error):
    return dict(rms_px=error, corners=40, minimum_depth_m=1.,
                per_camera={name:dict(rms_px=error,corners=10) for name in nominal['cameras']})
