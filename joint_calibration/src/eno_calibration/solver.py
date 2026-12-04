"""Offline joint calibration. Reads only nominal.json and measured observations.json."""
import argparse
import json
import time
from pathlib import Path
import numpy as np
from scipy.optimize import least_squares
from scipy.spatial.transform import Rotation
from .geometry import camera_order, corrected, fk, stereo_baselines_mm
from .frame_contract import resolve, station_id, validate_observation_domains
from .export import acceptance_policy, check_fit_quality, fit_is_well_constrained
from .rectification import ASYMMETRIC_TERMS, RADIAL_TERMS, correct_rectified_rays
from .stereo import fit_stereo_rigs
from .storage import write_json
from eno_localization.sources.planar_board import pose_candidates

class Problem:
    def __init__(self, dataset):
        self.nominal=json.loads((dataset/'nominal.json').read_text())
        self.cameras=camera_order(self.nominal)
        self.frame_contract=resolve(self.nominal)
        if len(self.cameras)!=4: raise ValueError('Expected four cameras')
        observations=json.loads((dataset/'observations.json').read_text())
        if not observations['complete']:raise ValueError('Incomplete dataset')
        self.frames=observations['frames']
        self.source_domain=validate_observation_domains(self.frames)
        self.frames=[dict(f,station_id=station_id(f),board_id=station_id(f)) for f in self.frames]
        self.K=np.array(self.nominal['rectified_K'])
        self.camera_nominal=np.array([self.nominal['cameras'][n] for n in self.cameras])
        self.rigs = {}
        self.station_ids=sorted({r['station_id'] for r in self.frames if r['split']=='train'})
        self.board_ids=self.station_ids  # Legacy report/API alias; one fixed board across stations.
        self.board_initial=[];self.initialization=[]
        for identity in self.station_ids:
            candidates=[]
            for f in self.frames:
                if f['split']!='train' or f['station_id']!=identity:continue
                for ci,name in enumerate(self.cameras[:2]):
                    record=f['cameras'][name]
                    if not record['accepted']:continue
                    poses=pose_candidates(record,self.K)
                    if poses:
                        rms,T=min(poses,key=lambda x:x[0])
                        candidates.append((self.camera_nominal[ci]@T,f['id'],name,rms))
            if not candidates:raise ValueError(f'No measured PnP initialization for station {identity}')
            transforms=np.array([a[0] for a in candidates])
            B=np.eye(4);B[:3,:3]=Rotation.from_matrix(transforms[:,:3,:3]).mean().as_matrix()
            B[:3,3]=np.median(transforms[:,:3,3],axis=0);self.board_initial.append(B)
            self.initialization.append({'board_id':identity,'method':'median bottom-camera PnP translations and mean rotations, using nominal camera mounts',
                'samples':[{'frame':a[1],'camera':a[2],'pnp_rms_px':a[3]} for a in candidates]})
        self.board_initial=np.array(self.board_initial)
        self.count=26+6*len(self.board_ids)
        self.data={split:self.flatten(split) for split in ['train','validation']}
        for i,name in enumerate(self.cameras):
            if not np.any(self.data['train']['camera_index']==i):raise ValueError('No training observations for '+name)

    def correspondences(self,record):
        return np.asarray(record['object_points'],float),np.asarray(record['pixels'],float)

    def flatten(self,split):
        frames=[r for r in self.frames if r['split']==split]
        obj=[];pixels=[];fi=[];ci=[];bi=[];groups=[]
        for i,frame in enumerate(frames):
            for j,name in enumerate(self.cameras):
                record=frame['cameras'][name]
                if not record['accepted']:continue
                a,b=self.correspondences(record);start=len(pixels)
                obj.extend(a);pixels.extend(b);fi.extend([i]*len(a));ci.extend([j]*len(a));bi.extend([self.station_ids.index(frame['station_id'])]*len(a))
                groups.append({'frame':frame['id'],'camera':name,'start':start,'stop':len(pixels)})
        measured = np.array([[f['cameras'][n].get('q_rad', f['q_rad']) for n in self.cameras] for f in frames])
        if measured.shape != (len(frames), 4, 4) or not np.isfinite(measured).all():
            raise ValueError(f'{split}: invalid joint encoder positions at exposure')
        return {'q':np.array([r['q_rad'] for r in frames]),'exposure_q':measured,'object':np.array(obj),'pixels':np.array(pixels),
                'frame_index':np.array(fi),'camera_index':np.array(ci),'board_index':np.array(bi),'groups':groups}

    def set_stereo_rigs(self, report):
        self.rigs = {self.cameras.index(value['right']): np.asarray(value['left_from_right'])
                     for value in report.values() if value['constrain_joint_fit']}

    @property
    def free_columns(self):
        return np.array([i for i in range(self.count) if i >= 24 or i//6 not in self.rigs])

    def decode(self,p):
        cams=np.array([corrected(T,p[6*i:6*i+6]) for i,T in enumerate(self.camera_nominal)])
        for right, left_from_right in self.rigs.items():
            cams[right] = cams[right-1] @ left_from_right
        offsets=np.array([0,p[24],p[25],0])
        boards=np.array([corrected(T,p[26+6*i:32+6*i]) for i,T in enumerate(self.board_initial)])
        return cams,offsets,boards

    def prediction(self,p,split='train', *, gains=None, optical_corrections=()):
        d=self.data[split];cams,offsets,boards=self.decode(p)
        q = d['exposure_q'][:, 2:]
        if gains is not None:
            reference = np.array([joint['reference_qpos'] for joint in self.nominal['chain']])
            q = reference + gains * (q - reference)
        poses = np.broadcast_to(cams, (len(q), *cams.shape)).copy()
        poses[:, 2:] = fk((q+offsets).reshape(-1, 4), self.nominal['chain']).reshape(-1, 2, 4, 4) @ cams[2:]
        T=poses[d['frame_index'],d['camera_index']];B=boards[d['board_index']]
        # B and T share THIS station's chassis frame, never global world/map/odom.
        station_points=np.einsum('nij,nj->ni',B[:,:3,:3],d['object'])+B[:,:3,3]
        camera=np.einsum('nji,nj->ni',T[:,:3,:3],station_points-T[:,:3,3])
        uv=camera[:,:2]/np.maximum(camera[:,2:3],.01)
        for index, coefficients in optical_corrections:
            mask = d['camera_index'] == index
            uv[mask] = correct_rectified_rays(uv[mask], coefficients)
        uv=uv*np.array([self.K[0,0],self.K[1,1]])+self.K[:2,2]
        uv+=np.maximum(.02-camera[:,2:3],0)*10000
        return uv,camera[:,2]

    def residual(self,p,split='train'):
        return (self.prediction(p,split)[0]-self.data[split]['pixels']).ravel()

    def metrics(self,p,split, **projection):
        uv,depth=self.prediction(p,split,**projection);e=np.linalg.norm(uv-self.data[split]['pixels'],axis=1)
        per_camera={}
        for i,name in enumerate(self.cameras):
            vals=e[self.data[split]['camera_index']==i]
            per_camera[name]={'corners':len(vals),'rms_px':float(np.sqrt(np.mean(vals**2))),'p95_px':float(np.percentile(vals,95)),'max_px':float(vals.max())}
        return {'corners':len(e),'rms_px':float(np.sqrt(np.mean(e**2))),'p95_px':float(np.percentile(e,95)),
                'max_px':float(e.max()),'minimum_depth_m':float(depth.min()),'per_camera':per_camera}


def _optimize(residual, start, active, bound, scale, evaluations=100):
    def expand(z):
        p = start.copy()
        p[active] = z
        return p

    limit = bound[active]
    fit = least_squares(lambda z: residual(expand(z)),
                        np.clip(start[active], -limit+1e-10, limit-1e-10),
                        bounds=(-limit, limit), x_scale=scale[active], loss='soft_l1', f_scale=1.,
                        max_nfev=evaluations, ftol=1e-9, xtol=1e-9, gtol=1e-8)
    return expand(fit.x), fit


def _fit_result(problem, label, p, fit, active, **correction):
    singular = np.linalg.svd(fit.jac, compute_uv=False)
    mounts, offsets, boards = problem.decode(p[:problem.count])
    result = dict(
        model=label, parameters=p.tolist(), success=bool(fit.success), message=fit.message,
        cost=float(fit.cost), nfev=fit.nfev, optimality=float(fit.optimality),
        jacobian_rank=int(np.count_nonzero(singular > singular[0]*1e-7)),
        parameter_count=len(active), jacobian_singular_values=singular.tolist(),
        active_bound_indices=active[np.flatnonzero(fit.active_mask)].tolist(),
        camera_transforms=dict(zip(problem.cameras, mounts.tolist())),
        frame_contract=problem.frame_contract, source_domain=problem.source_domain,
        board_transform_scope='station_local_chassis_from_board', station_ids=problem.station_ids,
        joint_offsets_rad=offsets.tolist(), board_transforms=dict(zip(map(str, problem.station_ids), boards.tolist())),
        stereo_baselines_mm=stereo_baselines_mm(mounts),
        **{s: problem.metrics(p[:problem.count], s, **correction) for s in ('train', 'validation')},
    )
    if correction:
        result.update(joint_scales=correction['gains'].tolist(),
                      optical_corrections={problem.cameras[i]: v.tolist() for i,v in correction['optical_corrections']})
    return result


def _fit_waist_model(problem, label, start, bound, scale, optics):
    n = problem.count
    stops = np.cumsum([width for _, width in optics])[:-1]

    def projection(p):
        blocks = np.split(p[n+4:], stops)
        return dict(gains=1 + p[n:n+4],
                    optical_corrections=tuple((index, block) for (index, _), block in zip(optics, blocks)))

    def residual(p):
        uv, _ = problem.prediction(p[:n], **projection(p))
        return (uv - problem.data['train']['pixels']).ravel()

    radial_size = len(RADIAL_TERMS)
    extra_size = len(ASYMMETRIC_TERMS) - radial_size
    optical_bound = np.r_[[.12, .12, .30, .30], [.10]*extra_size]
    optical_step = np.r_[[.03, .03, .10, .10], [.03]*extra_size]
    limit = np.concatenate((bound, [.10]*4, *(optical_bound[:width] for _, width in optics)))
    step = np.concatenate((scale, [.05]*4, *(optical_step[:width] for _, width in optics)))
    active = np.r_[problem.free_columns, np.arange(n, len(start))]
    try:
        p, fit = _optimize(residual, start, active, limit, step)
        result = _fit_result(problem, label, p, fit, active, **projection(p))
    except (ValueError, FloatingPointError, np.linalg.LinAlgError) as exc:
        return dict(success=False, error=str(exc))
    print(label, 'joint scales', result['joint_scales'],
          'validation RMS', result['validation']['rms_px'], flush=True)
    return result


def fit_waist_candidates(problem, base_parameters, bound, scale):
    """Fit per-session waist and rectified projection corrections on training views."""
    model_specs = (
        ('waist_only', ()),
        ('waist_and_head_optics', (2, 3)),
        ('waist_and_chassis_optics', (0, 1)),
        ('waist_and_four_camera_optics', (0, 1, 2, 3)),
    )
    seed = np.r_[base_parameters, np.zeros(4)]
    models = {}
    radial_size = len(RADIAL_TERMS)
    for label, indices in model_specs:
        start = np.r_[seed, np.zeros(radial_size*len(indices))]
        result = _fit_waist_model(problem, label, start, bound, scale,
                                  tuple((i, radial_size) for i in indices))
        models[label] = result
        if not indices and result['success']:
            seed = np.array(result['parameters'])
    return dict(candidate=True, frame_contract=problem.frame_contract,
                joint_names=[joint['name'] for joint in problem.nominal['chain']],
                joint_angle_model='q_ref + scale*(q_measured-q_ref) + offset',
                optical_parameter_order=list(RADIAL_TERMS), models=models)


def _first_training_pass(models, names, policy, rejections):
    for label, result in models:
        if 'error' in result:
            rejections[label] = result['error']
            continue
        try:
            check_fit_quality(result, names, policy, splits=('train',))
        except ValueError as exc:
            rejections[label] = str(exc)
            continue
        return result
    return None


def solve(dataset, output):
    dataset, output = Path(dataset), Path(output)
    if output.exists():
        raise SystemExit('Fit output exists; retain it and choose a new --output.')
    output.mkdir()
    problem = Problem(dataset)
    nominal_metrics = {s: problem.metrics(np.zeros(problem.count),s) for s in ('train', 'validation')}
    stereo = fit_stereo_rigs(dataset, problem)
    problem.set_stereo_rigs(stereo)
    print({label: result.get('baseline_mm') for label, result in stereo.items()}, flush=True)

    begin = time.monotonic()
    bound = np.r_[np.tile([.08]*3+[.15]*3, 4), [.08]*2, np.tile([.25]*6, len(problem.board_ids))]
    scale = np.r_[np.tile([.02]*3+[.04]*3, 4), [.02]*2, np.tile([.1]*6, len(problem.board_ids))]
    active = problem.free_columns
    static = active[(active < 24) | (active >= 26)]
    start, init = _optimize(problem.residual, np.zeros(problem.count), static, bound, scale)
    p, geometry = _optimize(problem.residual, start, active, bound, scale, evaluations=150)
    base = _fit_result(problem, 'rigid_kinematics', p, geometry, active)
    base.update(initialization_nfev=init.nfev, elapsed_seconds=time.monotonic()-begin)
    print('rigid model train RMS', base['train']['rms_px'], 'validation RMS', base['validation']['rms_px'], flush=True)

    candidates = fit_waist_candidates(problem, p, bound, scale)
    policy = acceptance_policy()
    models = candidates['models']
    training_rejections = {}
    best = _first_training_pass([(base['model'], base), *models.items()], problem.cameras, policy, training_rejections)
    if best is None:
        seed = models['waist_and_four_camera_optics']
        widths = [len(ASYMMETRIC_TERMS)]*2 + [len(RADIAL_TERMS)]*2
        joint_seed = seed.get('parameters', np.r_[p, np.zeros(4)])[:problem.count+4]
        optical_seed = seed.get('optical_corrections', {})
        blocks = [np.pad(optical_seed.get(name, []), (0, width-len(optical_seed.get(name, []))))
                  for name, width in zip(problem.cameras, widths)]
        start = np.concatenate((joint_seed, *blocks))
        label = 'waist_and_asymmetric_chassis_optics'
        result = _fit_waist_model(problem, label, start, bound, scale, tuple(enumerate(widths)))
        models[label] = result
        candidates['asymmetric_optical_parameter_order'] = list(ASYMMETRIC_TERMS)
        best = _first_training_pass([(label, result)], problem.cameras, policy, training_rejections)
    write_json(output/'waist_scale_candidates.json', candidates)
    if best is None:
        completed = [result for result in (base, *models.values()) if fit_is_well_constrained(result)]
        best = min(completed, key=lambda result: max(m['rms_px'] for m in result['train']['per_camera'].values()),
                   default=base)
    best['stereo_constraints'] = [label for label, result in stereo.items() if result['constrain_joint_fit']]
    write_json(output/'calibration.json', best)
    write_json(output/'fit_summary.json', dict(
        selection='First model to meet training quality, or lowest worst-camera training RMS for review; held-out views only scored',
        selected_model=best['model'], training_rejections=training_rejections,
        stereo_rigs=stereo, rigid_kinematics={key: base[key] for key in ('train', 'validation', 'stereo_baselines_mm')},
        baseline=nominal_metrics, initialization=problem.initialization,
        nominal_board_initial=problem.board_initial.tolist(), board_ids=problem.board_ids,
    ))
    print('selected', best['model'], 'train RMS', best['train']['rms_px'],
          'validation RMS', best['validation']['rms_px'], flush=True)
    return best


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('--dataset',type=Path,required=True)
    parser.add_argument('--output',type=Path,required=True)
    args=parser.parse_args()
    solve(args.dataset,args.output)

if __name__=='__main__':main()
