"""Build a simulation-only waist trajectory with simultaneous board visibility."""

import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path

import mujoco
import numpy as np
from scipy.spatial.transform import Rotation

from sim.common.robot_model import URDF
from .scene import CAMERAS, HOME, JOINTS, PROFILE, build_scene, camera_pose, save_scene
from .checks import Checks, LOW, HIGH, MAX_STEP, V_MAX, A_MAX, duration

DEFAULT_OUTPUT=Path(__file__).resolve().parents[2]/'output/sim/Head_Chassis_calibration/waist_joint_extrinsics'


def matrix(p,R):
    T=np.eye(4);T[:3,:3]=R;T[:3,3]=p
    return T


def state(data,q):
    def body(name):
        b=data.body(name)
        return matrix(b.xpos,b.xmat.reshape(3,3))
    board=body('ground_board')
    cameras={n:matrix(*camera_pose(data,n)) for n in CAMERAS}
    return {'waist_joint_names':['waist_joint1',*JOINTS],
            'waist_position_rad':[.6,*np.asarray(q).tolist()],
            'arm_position_rad':{'left':[0.]*7,'right':[0.]*7},
            'T_base_body_face':body('body_face').tolist(),
            'T_base_waist_link1':body('waist_link1').tolist(),
            'T_base_board':board.tolist(),
            'T_base_camera':{n:T.tolist() for n,T in cameras.items()},
            'T_camera_board':{n:(np.linalg.inv(T)@board).tolist() for n,T in cameras.items()}}


def create_plan(output,edge_x=1.25,tilt_deg=80.,stops=48):
    if stops<32:raise ValueError('At least 32 stops are required')
    output=Path(output);output.mkdir(parents=True,exist_ok=True)
    spec,model,data=build_scene(edge_x,tilt_deg)
    checks=Checks(model,data)
    home,reason=checks.check(HOME)
    if home is None:raise ValueError('Board is not simultaneously visible at pose2: '+reason)
    rng=np.random.default_rng(20261127)
    candidates=[home];features=[np.zeros(6)];rejected=Counter()
    p0,R0=camera_pose(data,CAMERAS[0])
    for q in rng.uniform(LOW,HIGH,(900,3)):
        result,reason=checks.check(q)
        if result is None:rejected[reason]+=1;continue
        p,R=camera_pose(data,CAMERAS[0])
        features.append(np.r_[(p-p0)/.25,Rotation.from_matrix(R0.T@R).as_rotvec()/.4])
        candidates.append(result)
    print(f'[search] {len(candidates)} visible candidates; selecting {stops} diverse reachable poses',flush=True)
    features=np.asarray(features)
    selected=[0];available=set(range(1,len(candidates)))
    while len(selected)<stops and available:
        indices=np.array(sorted(available))
        spread=np.linalg.norm(features[indices,None]-features[selected][None],axis=2).min(axis=1)
        index=int(indices[np.argmax(spread)]);available.remove(index)
        path,reason=checks.path(HOME,candidates[index]['q'])
        if path is None:rejected['unreachable:'+reason]+=1;continue
        selected.append(index)
    if len(selected)<stops:raise RuntimeError(f'Only {len(selected)} valid reachable poses; requested {stops}')
    # Visit nearby configurations first; use a checked home detour if needed.
    order=[selected.pop(0)]
    while selected:
        prev=np.array(candidates[order[-1]]['q'])
        next_index=min(selected,key=lambda i:np.linalg.norm(np.array(candidates[i]['q'])-prev))
        selected.remove(next_index);order.append(next_index)
    segments=[];captures=[];q=HOME.copy();elapsed=0.;path_margins=[]
    def append(target,capture_id=None):
        nonlocal q,elapsed
        results,reason=checks.path(q,target)
        if results is None:raise RuntimeError('Invalid segment: '+reason)
        path_margins.extend(r['static_com_margin_m'] for r in results)
        seconds=duration(q,target);hold=2. if capture_id is not None else 0.
        segments.append({'start_q_rad':q.tolist(),'target_q_rad':np.asarray(target).tolist(),
                         'move_s':seconds,'hold_s':hold,'capture_id':capture_id,'start_s':elapsed})
        elapsed+=seconds+hold;q=np.asarray(target)
    for capture_id,index in enumerate(order):
        target=np.asarray(candidates[index]['q'])
        if checks.path(q,target)[0] is None:append(HOME)
        append(target,capture_id)
        metrics,_=checks.check(target)
        captures.append({'id':capture_id,'split':'validation' if capture_id%6==5 else 'fit',
                         'capture_time_s':elapsed-1.,'capture_after_arrival_s':1.,
                         'state':state(data,target),'metrics':metrics})
    append(HOME)
    scene_path=save_scene(spec,model,output)
    scene_hash=hashlib.sha256(scene_path.read_bytes()).hexdigest()
    plan={'format':'sw1_fixed_base_head_chassis_v1','simulation_only':True,
          'board':{'model':'Q12-800-60','size_m':[.8,.6],'square_m':.06,'inner_corners':[11,8],
                   'printed_lower_edge_x_m':edge_x,'angle_from_floor_deg':tilt_deg,
                   'placement':'standing, rear lower edge on floor, facing robot'},
          'joint_names':list(JOINTS),'home_absolute_rad':HOME.tolist(),'mujoco_qpos':'absolute_rad - home_absolute_rad',
          'fixed_joints':{'waist_joint1':.6,'arms':'pose2','base':'fixed, no free joint'},
          'camera_names':list(CAMERAS),'image_size':[1632,1264],
          'camera_profile':json.loads(PROFILE.read_text()),
          'urdf_sha256':hashlib.sha256(URDF.read_bytes()).hexdigest(),
          'profile_sha256':hashlib.sha256(PROFILE.read_bytes()).hexdigest(),
          'scene':scene_path.name,'scene_sha256':scene_hash,'mujoco_version':mujoco.__version__,
          'scene_xml_reference':'scene.xml (inspection only; rounded numeric values)',
          'motion_limits':{'max_velocity_rad_s':V_MAX,'max_acceleration_rad_s2':A_MAX,
                           'checked_joint_step_rad':MAX_STEP,'planning_bounds_rad':[LOW.tolist(),HIGH.tolist()]},
          'collision_model':'Convex visual CAD; adjacent waist housings excluded; nonadjacent contacts checked',
          'optical_aperture_approximation':'Own unperforated CAD shell omitted only in each camera ray/render pass',
          'duration_s':elapsed,'segments':segments,'captures':captures,
          'geometry_validation':{'samples_checked':checks.samples,'min_static_com_margin_m':min(path_margins),
                                 'rejected_candidates':dict(rejected),'bottom_pose_drift_m':0.,
                                 'bottom_rotation_drift_rad':0.,'base_fixed':True,
                                 'scope':'kinematic simulation, not hardware dynamics or waist-drive qualification'}}
    (output/'trajectory.json').write_text(json.dumps(plan,indent=2)+'\n')
    print(f'[plan] {stops} stops / {4*stops} images; {elapsed:.1f} s; {checks.samples} checked configurations',flush=True)
    print(output.resolve(),flush=True)
    return plan,model,data


def legacy_main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output',type=Path,default=DEFAULT_OUTPUT)
    parser.add_argument('--board-edge-x',type=float,default=1.25)
    parser.add_argument('--board-angle',type=float,default=80.)
    parser.add_argument('--stops',type=int,default=48)
    args=parser.parse_args();create_plan(args.output,args.board_edge_x,args.board_angle,args.stops)


def main():
    from .front_sim import main as front_main
    front_main()


if __name__=='__main__':main()
