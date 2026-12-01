"""Run the complete SDK physics/firmware simulation; hooks only add scene and cameras."""
import argparse,json,signal,subprocess,sys,gc
from pathlib import Path
from types import SimpleNamespace
import numpy as np
import mujoco
from scipy.spatial.transform import Rotation
from example.sim import se1_mujoco_sim as sim
from eno_mujoco.stereo_camera import add_cameras,CameraPublisher
from .board import add_checkerboard
from ...geometry import make_transform,parent_poses
from ...storage import write_json

def main():
    p=argparse.ArgumentParser();p.add_argument('--directory',type=Path,required=True);a=p.parse_args();folder=a.directory
    gc_was_enabled=gc.isenabled()
    cfg=json.loads((folder/'camera_config.json').read_text());nominal=json.loads((folder/'nominal.json').read_text());plan=json.loads((folder/'plan.json').read_text());fixture=json.loads((folder/'fixture.json').read_text())
    B=np.array(fixture['world_from_board']);initial=np.array(fixture['initial_root'])
    original_add=sim._add_hand_actuators;added=False
    def add(spec,hand,urdf):
        nonlocal added
        original_add(spec,hand,urdf)
        if not added:
            add_checkerboard(spec);board=spec.body('calibration_checkerboard');board.pos=B[:3,3];board.quat=np.roll(Rotation.from_matrix(B[:3,:3]).as_quat(),1)
            add_cameras(spec,cfg)
            # Reuse chassis IMU sensor mechanism at the SDK waist IMU mount.
            from ..sdkpy.motion import source_config,sdk_root
            from stark_sdk_py.dynamics.waist_kinematics import WaistKinematics,IMU_BODY_FRAME
            wc=json.loads(source_config().read_text())['controllers']['waist']
            kin=WaistKinematics(str(sdk_root()/wc['urdf_path']),str(sdk_root()/wc['package_dirs']))
            frame=kin.robot.model.frames[kin.robot.model.getFrameId(IMU_BODY_FRAME)].placement
            quat=np.roll(Rotation.from_matrix(kin.imu_to_body_face_rotation()).as_quat(),1)
            spec.body('body_face').add_site(name='calibration_body_imu',pos=frame.translation,quat=quat,size=[.001]*3)
            for name,kind in [('cal_body_accel',mujoco.mjtSensor.mjSENS_ACCELEROMETER),('cal_body_gyro',mujoco.mjtSensor.mjSENS_GYRO),('cal_body_quat',mujoco.mjtSensor.mjSENS_FRAMEQUAT)]:
                spec.add_sensor(name=name,type=kind,objtype=mujoco.mjtObj.mjOBJ_SITE,objname='calibration_body_imu')
            added=True
    sim._add_hand_actuators=add
    forward=mujoco.mj_forward;initialized=False;publisher=None;overview=None
    def initialize(model,data):
        nonlocal initialized,publisher,overview
        if initialized:return forward(model,data)
        initialized=True
        if model.jnt_type[0]!=mujoco.mjtJoint.mjJNT_FREE:raise RuntimeError('SDK physics model has no free chassis')
        data.qpos[:2]=initial[:2,3];data.qpos[3:7]=np.roll(Rotation.from_matrix(initial[:3,:3]).as_quat(),1)
        for j,q in zip(nominal['chain'],plan[0]['q_rad']):data.qpos[model.joint(j['name']).qposadr[0]]=q
        forward(model,data)
        # Derive the actual simulator's nominal link geometry, not frozen-model guesses.
        reference=mujoco.MjData(model);forward(model,reference)
        parent=model.body('chassis_base').id;chain=[]
        for old in nominal['chain']:
            joint=model.joint(old['name']);body=int(joint.bodyid[0])
            P=make_transform(reference.xmat[parent].reshape(3,3),reference.xpos[parent]);C=make_transform(reference.xmat[body].reshape(3,3),reference.xpos[body])
            chain.append(dict(old,parent_from_body_zero=(np.linalg.inv(P)@C).tolist(),axis=joint.axis.tolist(),center=joint.pos.tolist(),reference_qpos=float(model.qpos0[int(joint.qposadr[0])]),limits_rad=joint.range.tolist()))
            parent=body
        nominal['chain']=chain;nominal['physics_source']='SDK complete se1_mujoco_sim model'
        q=np.array([data.qpos[model.joint(j['name']).qposadr[0]] for j in chain]);base=model.body('chassis_base').id;head=model.body('body_face').id
        actual=np.linalg.inv(make_transform(data.xmat[base].reshape(3,3),data.xpos[base]))@make_transform(data.xmat[head].reshape(3,3),data.xpos[head])
        error=float(np.max(abs(parent_poses(q,nominal)[0,2]-actual)))
        if error>1e-9:raise RuntimeError('Physics model FK does not match generated nominal')
        write_json(folder/'nominal.json',nominal)
        publisher=CameraPublisher(model,folder/'camera_config.json',folder)
        overview=subprocess.Popen([sys.executable,'-m','eno_calibration.adapters.simulation.physics_scene','--directory',str(folder)])
        gc.collect();gc.disable()  # Same bounded-control policy as eno_sdkpy.application.
        write_json(folder/'physics_ready.json',dict(fk_max_error=error,physics_stepped=True,initialized_once=True))
    mujoco.mj_forward=initialize
    original_state=sim.build_full_low_state
    def publish(data,maps,source_time_ns):
        if publisher is not None:publisher.publish(data,source_time_ns=source_time_ns)
        message=original_state(data,maps,source_time_ns)
        from dds_msg import IMUState_
        quat=data.sensor('cal_body_quat').data
        message.imu_state[1]=IMUState_(quaternion=quat.tolist(),gyroscope=np.rad2deg(data.sensor('cal_body_gyro').data).tolist(),
            accelerometer=data.sensor('cal_body_accel').data.tolist(),rpy=np.rad2deg(sim._quat_to_rpy(quat)).tolist(),temperature=0)
        return message
    sim.build_full_low_state=publish
    def stop(*_):raise KeyboardInterrupt
    signal.signal(signal.SIGTERM,stop);signal.signal(signal.SIGINT,stop)
    try:sim.run(SimpleNamespace(xml=sim.DEFAULT_XML_PATH,sim_dt=fixture.get("physics_dt",.001),state_hz_inv=.002,viewer_decimation=20,headless=True,realtime=True,use_shm=False,network_interface='lo'))
    finally:
        try:
            if overview is not None:
                overview.terminate()
                try:overview.wait(timeout=5)
                except subprocess.TimeoutExpired:
                    overview.kill();overview.wait()
        finally:
            try:
                if publisher is not None:publisher.close()
            finally:
                if gc_was_enabled:gc.enable()

if __name__=='__main__':main()
