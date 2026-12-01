"""Record actual physics-step motion; optional URDF effort intersection for tests."""
from pathlib import Path
import xml.etree.ElementTree as ET
import numpy as np


class MechanicalAudit:
    def __init__(self, model, sdk, *, enforce_urdf_effort=False):
        self.enforce_urdf_effort = enforce_urdf_effort
        path=Path(sdk.DEFAULT_XML_PATH).with_suffix('.urdf')
        efforts=sdk._urdf_effort_limits(path)
        joints={j.attrib['name']:j.find('limit').attrib for j in ET.parse(path).getroot().findall('joint') if j.find('limit') is not None}
        self.names=[];self.actuators=[];self.dofs=[];self.effort=[];self.speed=[]
        for i in range(model.nu):
            jid=int(model.actuator_trnid[i,0]);name=model.joint(jid).name
            if name in efforts:
                limit=efforts[name]
                if limit<=0:raise ValueError('Missing positive actuator effort: '+name)
                for ranges,flags in (((model.actuator_ctrlrange,model.actuator_ctrllimited),(model.actuator_forcerange,model.actuator_forcelimited)) if enforce_urdf_effort else ()):
                    lower,upper=(-limit,limit)
                    if flags[i]:lower=max(lower,float(ranges[i,0]));upper=min(upper,float(ranges[i,1]))
                    if lower>=upper:raise ValueError('Empty mechanical effort range: '+name)
                    ranges[i]=[lower,upper];flags[i]=1
                self.names.append(name);self.actuators.append(i);self.dofs.append(int(model.jnt_dofadr[jid]));self.effort.append(limit);self.speed.append(float(joints[name].get('velocity',0)))
            elif enforce_urdf_effort and not model.actuator_forcelimited[i]:
                raise ValueError('Unbounded actuator: '+name)
        self.maximum_speed=np.zeros(len(self.names));self.maximum_effort=np.zeros(len(self.names));self.steps=0

    def observe(self,data):
        self.maximum_speed=np.maximum(self.maximum_speed,np.abs(data.qvel[self.dofs]))
        self.maximum_effort=np.maximum(self.maximum_effort,np.abs(data.actuator_force[self.actuators]))
        self.steps+=1

    def report(self):
        return dict(steps=self.steps,record_only=True,urdf_effort_enforced=self.enforce_urdf_effort,torque_policy="URDF intersection" if self.enforce_urdf_effort else "original SDK/model configuration",joints={n:dict(velocity_limit_rad_s=v,urdf_reference_effort_nm=e,max_velocity_rad_s=float(mv),max_effort_nm=float(me)) for n,v,e,mv,me in zip(self.names,self.speed,self.effort,self.maximum_speed,self.maximum_effort)})
