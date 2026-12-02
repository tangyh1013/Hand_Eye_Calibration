"""Offline joint calibration. Reads only nominal.json and measured observations.json."""
import json, time, argparse
import traceback
from pathlib import Path
import numpy as np
from scipy.optimize import least_squares
from scipy.spatial.transform import Rotation
from .geometry import corrected, parent_poses, camera_order
from .frame_contract import resolve, station_id, validate_observation_domains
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
                        parents=parent_poses(f['q_rad'],self.nominal)[0]
                        candidates.append((parents[ci]@self.camera_nominal[ci]@T,f['id'],name,rms))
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
        return {'q':np.array([r['q_rad'] for r in frames]),'object':np.array(obj),'pixels':np.array(pixels),
                'frame_index':np.array(fi),'camera_index':np.array(ci),'board_index':np.array(bi),'groups':groups}

    def decode(self,p):
        cams=np.array([corrected(T,p[6*i:6*i+6]) for i,T in enumerate(self.camera_nominal)])
        offsets=np.array([0,p[24],p[25],0])
        boards=np.array([corrected(T,p[26+6*i:32+6*i]) for i,T in enumerate(self.board_initial)])
        return cams,offsets,boards

    def prediction(self,p,split='train', *, gains=None, optical_corrections=()):
        d=self.data[split];cams,offsets,boards=self.decode(p)
        q = d['q']
        if gains is not None:
            reference = np.array([joint['reference_qpos'] for joint in self.nominal['chain']])
            q = reference + gains * (q - reference)
        poses=parent_poses(q+offsets,self.nominal)@cams[None]
        T=poses[d['frame_index'],d['camera_index']];B=boards[d['board_index']]
        # B and T share THIS station's chassis frame, never global world/map/odom.
        station_points=np.einsum('nij,nj->ni',B[:,:3,:3],d['object'])+B[:,:3,3]
        camera=np.einsum('nji,nj->ni',T[:,:3,:3],station_points-T[:,:3,3])
        uv=camera[:,:2]/np.maximum(camera[:,2:3],.01)
        for index, (dfx, dfy, k1, k2) in optical_corrections:
            mask = d['camera_index'] == index
            u = uv[mask]
            radius2 = np.sum(u * u, axis=1, keepdims=True)
            uv[mask] = u * [1 + dfx, 1 + dfy] * (1 + k1 * radius2 + k2 * radius2 ** 2)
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


def fit_waist_candidates(problem, base_parameters, lower, scale):
    """Fit independent candidate models on the training poses of this acquisition."""
    n = problem.count
    model_specs = (
        ('waist_only', ()),
        ('waist_and_chassis_optics', (0, 1)),
        ('waist_and_head_optics', (2, 3)),
    )
    seed = np.r_[base_parameters, np.zeros(4)]
    models = {}
    for label, indices in model_specs:
        def projection(p):
            return dict(gains=1 + p[n:n+4],
                        optical_corrections=tuple(zip(indices, p[n+4:].reshape(-1, 4))))

        def residual(p):
            uv, _ = problem.prediction(p[:n], **projection(p))
            return (uv - problem.data['train']['pixels']).ravel()

        bound = np.r_[-lower, [.10]*4, np.tile([.12,.12,.30,.30], len(indices))]
        step = np.r_[scale, [.05]*4, np.tile([.03,.03,.10,.10], len(indices))]
        start = np.clip(np.r_[seed, np.zeros(4*len(indices))], -bound+1e-10, bound-1e-10)
        try:
            fit = least_squares(residual, start, bounds=(-bound, bound), x_scale=step,
                                loss='soft_l1', f_scale=1., max_nfev=100,
                                ftol=1e-8, xtol=1e-8, gtol=1e-8)
            p = fit.x
            sv = np.linalg.svd(fit.jac, compute_uv=False)
            mounts, offsets, boards = problem.decode(p[:n])
            correction = projection(p)
            result = dict(
                success=bool(fit.success), message=fit.message, parameters=p.tolist(),
                jacobian_rank=int(np.count_nonzero(sv > sv[0]*1e-7)), parameter_count=len(p),
                active_bound_indices=np.flatnonzero(fit.active_mask).tolist(),
                joint_scales=correction['gains'].tolist(), joint_offsets_rad=offsets.tolist(),
                optical_corrections={problem.cameras[i]: v.tolist() for i,v in correction['optical_corrections']},
                camera_transforms=dict(zip(problem.cameras, mounts.tolist())),
                board_transforms=dict(zip(map(str, problem.station_ids), boards.tolist())),
                **{split: problem.metrics(p[:n], split, **correction) for split in ('train', 'validation')},
            )
        except (ValueError, FloatingPointError, np.linalg.LinAlgError) as exc:
            traceback.print_exc()
            models[label] = dict(success=False, error=str(exc))
            continue
        models[label] = result
        if not indices and fit.success:
            seed = p
        print(label, 'joint scales', result['joint_scales'],
              'validation RMS', result['validation']['rms_px'], flush=True)
    return dict(candidate=True, frame_contract=problem.frame_contract,
                joint_names=[joint['name'] for joint in problem.nominal['chain']],
                joint_angle_model='q_ref + scale*(q_measured-q_ref) + offset',
                optical_model='u = [X/Z,Y/Z]; r2 = dot(u,u); u_corrected = u*[1+dfx,1+dfy]*(1+k1*r2+k2*r2**2)',
                optical_parameter_order=['dfx','dfy','k1','k2'], models=models)


def solve(dataset, output):
    from types import SimpleNamespace
    a=SimpleNamespace(dataset=Path(dataset),output=Path(output))
    if a.output.exists():raise SystemExit('Fit output exists; retain it and choose a new --output.')
    a.output.mkdir();problem=Problem(a.dataset);n=problem.count
    lower=np.r_[np.tile([-.08]*3+[-.15]*3,4),[-.08]*2,np.tile([-.25]*6,len(problem.board_ids))]
    upper=-lower
    scale=np.r_[np.tile([.02]*3+[.04]*3,4),[.02]*2,np.tile([.1]*3+[.1]*3,len(problem.board_ids))]
    static_columns=np.r_[np.arange(24),np.arange(26,n)]
    results=[];rng=np.random.default_rng(7513)
    for trial in range(1):
        start=np.zeros(n)
        if trial:
            for ci in range(4):
                start[ci*6:ci*6+3]=rng.normal(0,.004,3);start[ci*6+3:ci*6+6]=rng.normal(0,np.deg2rad(.5),3)
        begin=time.monotonic()
        def staged(z):
            p=start.copy();p[static_columns]=z;return problem.residual(p)
        init=least_squares(staged,start[static_columns],bounds=(lower[static_columns],upper[static_columns]),
            loss='soft_l1',f_scale=1.,x_scale=scale[static_columns],max_nfev=100,ftol=1e-9,xtol=1e-9,gtol=1e-8)
        start[static_columns]=init.x
        fit=least_squares(problem.residual,start,bounds=(lower,upper),loss='soft_l1',f_scale=1.,x_scale=scale,
                          max_nfev=150,ftol=1e-10,xtol=1e-10,gtol=1e-8)
        singular=np.linalg.svd(fit.jac,compute_uv=False)
        cams,offsets,boards=problem.decode(fit.x)
        result={'trial':trial,'success':bool(fit.success),'message':fit.message,'cost':float(fit.cost),
          'nfev':fit.nfev,'initialization_nfev':init.nfev,'optimality':float(fit.optimality),'elapsed_seconds':time.monotonic()-begin,
          'parameters':fit.x.tolist(),'camera_transforms':{name:cam.tolist() for name,cam in zip(problem.cameras,cams)},
          'frame_contract':problem.frame_contract,'source_domain':problem.source_domain,
          'board_transform_scope':'station_local_chassis_from_board',
          'station_ids':problem.board_ids,
          'joint_offsets_rad':offsets.tolist(),'board_transforms':{str(i):B.tolist() for i,B in zip(problem.board_ids,boards)},
          'train':problem.metrics(fit.x,'train'),'validation':problem.metrics(fit.x,'validation'),
          'jacobian_rank':int(sum(singular>singular[0]*1e-7)),'parameter_count':n,'jacobian_singular_values':singular.tolist(),
          'active_bound_indices':np.flatnonzero(fit.active_mask).tolist()}
        results.append(result)
        print(json.dumps({k:result[k] for k in ['trial','success','cost','elapsed_seconds','joint_offsets_rad','jacobian_rank']}),flush=True)
    best=min(results,key=lambda r:r['cost'])
    (a.output/'calibration.json').write_text(json.dumps(best,indent=2))
    report={'selection':'lowest training robust cost; no truth or validation score used for selection',
      'selected_trial':best['trial'],'baseline':{s:problem.metrics(np.zeros(n),s) for s in ['train','validation']},
      'initialization':problem.initialization,'nominal_board_initial':problem.board_initial.tolist(),
      'board_ids':problem.board_ids,'trials':[{'trial':r['trial'],'cost':r['cost'],'success':r['success'],'validation_rms_px':r['validation']['rms_px']} for r in results]}
    (a.output/'fit_summary.json').write_text(json.dumps(report,indent=2))
    print('selected',best['trial'],'train RMS',best['train']['rms_px'],'validation RMS',best['validation']['rms_px'],flush=True)
    candidates = fit_waist_candidates(problem, np.asarray(best['parameters']), lower, scale)
    write_json(a.output/'waist_scale_candidates.json', candidates)

    return best


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('--dataset',type=Path,required=True)
    parser.add_argument('--output',type=Path,required=True)
    args=parser.parse_args()
    solve(args.dataset,args.output)

if __name__=='__main__':main()
