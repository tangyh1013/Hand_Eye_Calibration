import xml.etree.ElementTree as ET
from types import SimpleNamespace
import mujoco
import pytest
from eno_calibration.adapters.simulation.mechanics import MechanicalAudit


def model_and_sdk(tmp_path,existing=None):
    path=tmp_path/'model.xml'
    (tmp_path/'model.urdf').write_text('<robot name="test"><joint name="steer" type="revolute"><limit effort="6" velocity="29"/></joint></robot>')
    def efforts(p):return {j.attrib['name']:float(j.find('limit').attrib['effort']) for j in ET.parse(p).getroot().findall('joint')}
    bounds='' if existing is None else ' ctrllimited="true" ctrlrange="-3 3" forcelimited="true" forcerange="-3 3"'
    model=mujoco.MjModel.from_xml_string('<mujoco><worldbody><body><joint name="steer" type="hinge"/><geom type="sphere" size=".1" mass="1"/></body></worldbody><actuator><motor joint="steer"'+bounds+'/></actuator></mujoco>')
    return model,SimpleNamespace(DEFAULT_XML_PATH=path,_urdf_effort_limits=efforts)


@pytest.mark.parametrize('existing,expected',[(None,6.),(3.,3.)])
def test_actual_actuator_effort_is_bounded_without_raising_existing_limit(tmp_path,existing,expected):
    model,sdk=model_and_sdk(tmp_path,existing);audit=MechanicalAudit(model,sdk,enforce_urdf_effort=True);data=mujoco.MjData(model)
    for _ in range(5):
        data.ctrl[0]=80.;mujoco.mj_step(model,data);audit.observe(data)
        assert abs(data.actuator_force[0])<=expected
    assert audit.report()['joints']['steer']['max_effort_nm']<=expected
    assert audit.report()['steps']==5


def test_default_audit_preserves_sdk_torque_configuration(tmp_path):
    import numpy as np
    model,sdk=model_and_sdk(tmp_path)
    before=[x.copy() for x in (model.actuator_ctrlrange,model.actuator_ctrllimited,model.actuator_forcerange,model.actuator_forcelimited)]
    audit=MechanicalAudit(model,sdk)
    for actual,expected in zip((model.actuator_ctrlrange,model.actuator_ctrllimited,model.actuator_forcerange,model.actuator_forcelimited),before):
        np.testing.assert_array_equal(actual,expected)
    data=mujoco.MjData(model);data.ctrl[0]=80.;mujoco.mj_step(model,data);audit.observe(data)
    assert audit.report()['joints']['steer']['max_effort_nm']==80.
    assert not audit.report()['urdf_effort_enforced']
