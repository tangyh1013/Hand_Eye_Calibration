"""Validate and export the fitted four-camera model, including any corrections."""
import hashlib
import json
import os
from pathlib import Path
import tempfile
import argparse

import numpy as np
from .frame_contract import resolve, static_mounts
from .rectification import ASYMMETRIC_TERMS, RADIAL_TERMS


def acceptance_policy(acceptance_path=None):
    policy_path = Path(acceptance_path) if acceptance_path else Path(__file__).resolve().parents[2]/'configs/acceptance.json'
    policy = json.loads(policy_path.read_text())
    limit = policy['max_reprojection_rms_px']
    if isinstance(limit, bool) or not isinstance(limit, (int, float)) or not np.isfinite(limit) or limit <= 0:
        raise ValueError('Invalid calibration acceptance limit')
    return policy


def fit_is_well_constrained(fit):
    return fit['success'] and fit['jacobian_rank'] == fit['parameter_count'] and not fit['active_bound_indices']


def check_fit_quality(fit, names, policy, splits=('train', 'validation')):
    if not fit_is_well_constrained(fit):
        raise ValueError('Fit did not pass convergence/rank/bounds checks')
    limit = policy['max_reprojection_rms_px']
    for split in splits:
        metrics = fit[split]
        per_camera = metrics.get('per_camera', {})
        if set(per_camera) != set(names):
            raise ValueError(f'{split} requires metrics for every camera')
        for label, item in [('all', metrics), *per_camera.items()]:
            error = item.get('rms_px')
            if (isinstance(error, bool) or not isinstance(error, (int, float)) or
                    not np.isfinite(error) or error < 0 or error >= limit or item.get('corners', 0) <= 0):
                raise ValueError(f'{split}/{label} failed calibration quality acceptance')
        if not np.isfinite(metrics.get('minimum_depth_m', float('nan'))) or metrics['minimum_depth_m'] <= 0:
            raise ValueError(f'{split} has invalid calibration depth')


def config_for(direction, *, fit_path, nominal_path, simulation_only, acceptance_path=None):
    source = Path(fit_path)
    fit = json.loads(source.read_text())
    nominal = json.loads(Path(nominal_path).read_text())
    contract=resolve(nominal)
    if 'frame_contract' in fit and fit['frame_contract']!=contract:
        raise ValueError('Fit and nominal frame contracts differ')
    names = list(nominal['camera_parents'])
    if len(names) != 4 or set(fit['camera_transforms']) != set(names):
        raise ValueError(f'{direction}: expected this group’s four camera transforms')
    policy = acceptance_policy(acceptance_path)
    try:
        check_fit_quality(fit, names, policy)
    except ValueError as exc:
        raise ValueError(f'{direction}: {exc}') from exc
    offsets = np.asarray(fit['joint_offsets_rad'], dtype=float)
    if offsets.shape != (4,) or not np.isfinite(offsets).all() or np.any(offsets[[0, 3]] != 0):
        raise ValueError(f'{direction}: invalid joint offsets')
    cameras = {}
    for name in names:
        transform = np.asarray(fit['camera_transforms'][name], dtype=float)
        if (transform.shape != (4, 4) or not np.isfinite(transform).all()
                or not np.allclose(transform[3], [0, 0, 0, 1], atol=1e-10, rtol=0)
                or not np.allclose(transform[:3, :3].T @ transform[:3, :3], np.eye(3), atol=1e-9, rtol=0)
                or not np.isclose(np.linalg.det(transform[:3, :3]), 1, atol=1e-9, rtol=0)):
            raise ValueError(f'{name}: invalid rigid transform')
        cameras[name] = dict(parent=nominal['camera_parents'][name],
                             chain_depth=nominal['camera_chain_depths'][name],
                             parent_from_optical=transform.tolist())
    config = dict(
        schema_version=1, simulation_only=simulation_only, hardware_validated=False,
        frame_contract=contract, static_transforms=static_mounts(contract,cameras),
        calibration_scope='independent_four_camera', camera_group=direction,
        transform_convention='parent_from_optical; metres',
        joint_correction='q_corrected = q_measured + joint_offsets_rad',
        joint_names=[joint['name'] for joint in nominal['chain']],
        joint_offsets_rad=offsets.tolist(), fixed_joint_indices=[0, 3],
        kinematic_chain=nominal['chain'], cameras=cameras,
        source=dict(fit_file=source.name,
                    fit_sha256=hashlib.sha256(source.read_bytes()).hexdigest()),
        acceptance=dict(policy=policy, status='passed', hardware_accuracy_validated=False),
        validation=dict(train_reprojection_rms_px=fit['train']['rms_px'],
                        held_out_reprojection_rms_px=fit['validation']['rms_px']),
    )
    if 'model' in fit:
        config['fit_model'] = fit['model']
    if 'stereo_baselines_mm' in fit:
        config['stereo_baselines_mm'] = fit['stereo_baselines_mm']
    if 'joint_scales' in fit:
        scales = np.asarray(fit['joint_scales'], dtype=float)
        if scales.shape != (4,) or not np.isfinite(scales).all() or np.any(scales <= 0):
            raise ValueError(f'{direction}: invalid joint scales')
        config.update(schema_version=2, joint_scales=scales.tolist(),
                      joint_reference_rad=[joint['reference_qpos'] for joint in nominal['chain']],
                      joint_correction='q_corrected = q_ref + joint_scales * (q_measured - q_ref) + joint_offsets_rad')
    optics = fit.get('optical_corrections', {})
    if optics:
        radial_size, asymmetric_size = len(RADIAL_TERMS), len(ASYMMETRIC_TERMS)
        for name, coefficients in optics.items():
            values = np.asarray(coefficients, dtype=float)
            if name not in names or values.shape not in ((radial_size,), (asymmetric_size,)) or not np.isfinite(values).all():
                raise ValueError(f'{direction}: invalid rectified projection correction for {name}')
        asymmetric = any(len(values) == asymmetric_size for values in optics.values())
        terms = ASYMMETRIC_TERMS if asymmetric else RADIAL_TERMS
        formula = ('u=[X/Z,Y/Z], r2=dot(u,u), radial=1+k1*r2+k2*r2**2, '
                   'u_corrected=(u*radial + [dx,dy])*[1+dfx,1+dfy]')
        if asymmetric:
            formula += ', dx and dy are sums of the named monomials in x=X/Z and y=Y/Z'
        else:
            formula += ', dx=dy=0'
        config.update(schema_version=3 if asymmetric else 2, rectified_projection=dict(
            K=nominal['rectified_K'], coefficient_order=list(terms),
            coefficients_by_camera={name: values+[0.]*(len(terms)-len(values)) for name, values in optics.items()},
            model=formula,
        ))
    return config


def write_configs(configs, output):
    output = Path(output)
    output.mkdir(parents=True, exist_ok=True)
    for direction, config in configs.items():
        target = output / (direction + '_calibration.json')
        fd, temporary = tempfile.mkstemp(prefix=target.name + '.', dir=output)
        try:
            with os.fdopen(fd, 'w') as stream:
                json.dump(config, stream, ensure_ascii=False, indent=2, allow_nan=False)
                stream.write('\n')
            os.replace(temporary, target)
        finally:
            Path(temporary).unlink(missing_ok=True)
        print(f'{direction}: {target}', flush=True)
