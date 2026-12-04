"""Evaluation only: simulator truth never participates in fitting or capture."""
import argparse
import json
from pathlib import Path

import numpy as np

from ...export import check_fit_quality
from ...geometry import camera_order, parent_poses, pose_error
from ...paths import calibration_root
from ...storage import write_json


def evaluate(root, folder, group, *, fit_directory=None):
    root, folder = Path(root), Path(folder)
    fit_directory = Path(fit_directory) if fit_directory is not None else folder/'fit'
    observations = json.loads((folder/'observations.json').read_text())
    if not observations['complete'] or not observations.get('physics_stepped'):
        raise ValueError('Evaluation requires complete physical simulation observations')
    nominal = json.loads((folder/'nominal.json').read_text())
    fit = json.loads((fit_directory/'calibration.json').read_text())
    truth = json.loads((root/'assets/simulation'/group/'checkerboard/dataset/truth.json').read_text())
    names = camera_order(nominal)
    plan = json.loads((root/'configs'/group/'plan.json').read_text())
    validation = [r for r in plan if r['split'] == 'validation']
    q = np.array([r['q_rad'] for r in validation])
    ref = np.array([joint['reference_qpos'] for joint in nominal['chain']])
    corrected_q = ref + np.asarray(fit.get('joint_scales', [1.]*4))*(q-ref) + fit['joint_offsets_rad']
    true_mounts = np.array([truth['cameras'][n] for n in names])
    fitted_mounts = np.array([fit['camera_transforms'][n] for n in names])
    actual = parent_poses(q, nominal) @ true_mounts
    estimate = parent_poses(corrected_q, nominal) @ fitted_mounts
    depths = [.3, .5, .8, 1.2]
    pts = np.array([[x*z, y*z, z, 1.] for z in depths for x in (-.15, 0, .15) for y in (-.1, 0, .1)])
    delta = np.einsum('ncij,pj->ncpi', estimate-actual, pts)[..., :3]*1000
    point_error = np.linalg.norm(delta, axis=-1)
    cameras = {}
    for i, name in enumerate(names):
        e = point_error[:, i]
        xy = np.linalg.norm(delta[:, i, :, :2], axis=-1)
        cameras[name] = dict(
            mount_error=pose_error(fitted_mounts[i], true_mounts[i]),
            near_range_point_error_mm=dict(rms=float(np.sqrt(np.mean(e*e))), max=float(e.max()),
                                           xy_rms=float(np.sqrt(np.mean(xy*xy))), xy_max=float(xy.max())),
        )
    summary = fit_directory/'fit_summary.json'
    independent = json.loads(summary.read_text()).get('stereo_rigs', {}) if summary.is_file() else {}
    stereo = {}
    for i, label in ((0, 'chassis'), (2, 'head')):
        expected = np.linalg.solve(true_mounts[i], true_mounts[i+1])
        solved = np.linalg.solve(fitted_mounts[i], fitted_mounts[i+1])
        truth_mm = float(np.linalg.norm(expected[:3, 3])*1000)
        fit_mm = float(np.linalg.norm(solved[:3, 3])*1000)
        stereo[label] = dict(left=names[i], right=names[i+1], truth_baseline_mm=truth_mm,
                             fit_baseline_mm=fit_mm, baseline_error_mm=fit_mm-truth_mm,
                             relative_pose_error=pose_error(solved, expected),
                             stereo_image_validation=independent.get(label, {}).get('validation'),
                             stereo_pixel_domain=independent.get(label, {}).get('pixel_domain'))

    counts = {split: sum(f['split'] == split for f in observations['frames']) for split in ('train', 'validation')}
    issues = []
    if len(observations['frames']) != len(plan) or counts['validation'] != len(validation):
        issues.append('Incomplete physical motion plan or held-out split')
    try:
        check_fit_quality(fit, names, {'max_reprojection_rms_px': 1.})
    except (KeyError, ValueError) as exc:
        issues.append(str(exc))
    for label, result in stereo.items():
        if abs(result['baseline_error_mm']) >= .5 or abs(result['fit_baseline_mm']-60.) >= .5:
            issues.append(f'{label} baseline exceeded the 60 mm ±0.5 mm target')
        check = result['stereo_image_validation']
        if (not check or check['pairs'] != counts['validation'] or check['rms_px'] is None
                or max(check['left_to_right_rms_px'], check['right_to_left_rms_px']) >= 1.):
            issues.append(f'{label} requires complete bidirectional held-out stereo RMS below 1 px')

    return dict(
        physics_stepped=True, group=group, fit_model=fit.get('model'),
        captured_poses=len(observations['frames']), training_poses=counts['train'],
        held_out_poses=counts['validation'], stereo=stereo, target_passed=not issues, issues=issues,
        evaluation_q_rad=q.tolist(), optical_points_m=pts[:, :3].tolist(),
        point_errors_mm=point_error.tolist(), sample_ids=[r['id'] for r in validation], depths_m=depths,
        cameras=cameras, train_rms_px=fit['train']['rms_px'], held_out_rms_px=fit['validation']['rms_px'],
        held_out_per_camera=fit['validation'].get('per_camera'),
        jacobian_rank=fit['jacobian_rank'], parameter_count=fit['parameter_count'],
        joint_offsets_rad=fit['joint_offsets_rad'],
        scope='Known physical simulator mounts and held-out images. Point errors use fixed joint poses and optical depths.',
    )


def compare(baseline,candidate):
    if baseline['sample_ids']!=candidate['sample_ids'] or baseline['depths_m']!=candidate['depths_m'] or list(baseline['cameras'])!=list(candidate['cameras']):
        raise ValueError('Accuracy comparison requires identical evaluation samples and camera ordering')
    for key in ('evaluation_q_rad','optical_points_m'):
        if baseline[key]!=candidate[key]:raise ValueError('Accuracy comparison requires identical evaluation geometry')
    a,b=np.asarray(candidate['point_errors_mm']),np.asarray(baseline['point_errors_mm'])
    if a.shape!=b.shape or not np.isfinite(a).all() or not np.isfinite(b).all():raise ValueError('Invalid pointwise error arrays')
    change=a-b
    mount={n:candidate['cameras'][n]['mount_error']['translation_mm']-baseline['cameras'][n]['mount_error']['translation_mm'] for n in baseline['cameras']}
    return dict(max_point_error_increase_mm=float(change.max()),mount_translation_increase_mm=mount,
                within_2mm=bool(change.max()<=2 and max(mount.values())<=2))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--session', type=Path, required=True)
    parser.add_argument('--group', choices=('front', 'rear'), required=True)
    args = parser.parse_args()
    directory = args.session/'fit'
    report = evaluate(calibration_root(), args.session/'dataset', args.group, fit_directory=directory)
    path = directory/'simulation_validation.json'
    write_json(path, report)
    print(json.dumps({key: report[key] for key in (
        'captured_poses', 'held_out_poses', 'held_out_rms_px', 'stereo', 'target_passed', 'issues',
    )}, ensure_ascii=False, indent=2))
    print(path)
    if not report['target_passed']:
        raise SystemExit(1)


if __name__ == '__main__':
    main()
