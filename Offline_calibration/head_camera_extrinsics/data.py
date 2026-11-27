"""Audited image observations and FK recomputed from measured joint positions."""

import json
from pathlib import Path
import numpy as np

from Offline_calibration.geometry import from_vector, pose_error
from Offline_calibration.verify_intrinsics.mei import MeiCamera
from Offline_calibration.verify_intrinsics.read_eeprom import digest
from Offline_calibration.head_camera_extrinsics.solver import EYES
from real.common.motion import ARM_NAMES, GripperKinematics, vector
from real.common.capture_feedback import relative_gripper_transform


def load_observations(dataset, verification):
    dataset, verification = Path(dataset).resolve(), Path(verification).resolve()
    manifest = json.loads((dataset/'dataset_manifest.json').read_text())
    checked = json.loads((verification/'summary.json').read_text())
    intrinsic_data = json.loads((verification/'intrinsics.json').read_text())
    if (manifest['format'] != 'sw1_head_eye_to_hand_capture_v1'
        or manifest['reference_frame'] != 'body_face' or manifest['gripper_frame'] != 'r_wrist'
        or not manifest['completed'] or checked['format'] != 'sw1_fixed_mei_intrinsics_verification_v1'):
        raise ValueError('Expected a completed body_face/r_wrist head capture and verified Mei observations')
    for name,expected in checked['input_sha256'].items():
        if digest(dataset/name) != expected:
            raise ValueError(f'Observation cache belongs to a different or changed dataset: {name}')
    if digest(verification/'intrinsics.json') != checked['intrinsics_sha256']:
        raise ValueError('Intrinsics changed since corner verification')
    for record in intrinsic_data['cameras'].values():
        if digest(verification/record['raw_file']) != record['raw_sha256']:
            raise ValueError('EEPROM raw snapshot checksum mismatch')
    cameras = {eye:MeiCamera.from_record(intrinsic_data['cameras'][eye]) for eye in EYES}
    points = np.asarray(manifest['board']['object_points_m'],float)
    x,y = np.meshgrid(np.arange(11)*.006,np.arange(8)*.006)
    if not np.allclose(points,np.c_[x.ravel(),y.ravel(),np.zeros(88)],rtol=0,atol=1e-12):
        raise ValueError('Expected 11x8 inner corners with first-corner origin and 6 mm cells')
    urdf = dataset/manifest['robot_model']['path']
    if digest(urdf) != manifest['robot_model']['sha256']:
        raise ValueError('Captured URDF snapshot checksum mismatch')
    fk = GripperKinematics(urdf)
    observations = [json.loads(line) for line in (verification/'per_image.jsonl').read_text().splitlines()]
    by_key = {(r['id'],r['camera_id']):r for r in observations}
    samples = [json.loads(line) for line in (dataset/'samples.jsonl').read_text().splitlines()]
    if len(by_key) != len(observations) or len(observations) != 2*len(samples):
        raise ValueError('Duplicate or missing per-image observations')
    rows, excluded, fk_errors, speeds, gaps = [], [], [], [], []
    for sample in samples:
        for eye in EYES:
            record = sample['cameras'][eye]
            row = by_key[(sample['id'],eye)]
            if row['image'] != record['image'] or row['use'] != sample['use']:
                raise ValueError('Image observation identity/split mismatch')
            image = (dataset/record['image']).resolve()
            image.relative_to(dataset)
            if digest(image) != record['sha256']:
                raise ValueError(f'Captured image changed: {image}')
            if tuple(record['joint_names']) != ARM_NAMES:
                raise ValueError('Unexpected measured arm-joint ordering')
            q = vector(record['observed_q_rad'],14,'measured arm positions')
            reconstructed = []
            for group in ('left_arm','right_arm'):
                bracket = record['feedback_pairing'][group]
                alpha = bracket['interpolation_fraction']
                if not 0 <= alpha <= 1 or not 0 <= bracket['bracket_gap_ns'] <= 50_000_000:
                    raise ValueError('Invalid exposure/feedback interpolation bracket')
                reconstructed.extend((1-alpha)*np.array(bracket['before']['position'])
                                     +alpha*np.array(bracket['after']['position']))
                gaps.append(bracket['bracket_gap_ns']/1e6)
            if not np.allclose(q,reconstructed,atol=1e-12,rtol=0):
                raise ValueError('Measured positions disagree with stored feedback interpolation')
            G = relative_gripper_transform(fk,q,'r_wrist')
            stored = np.asarray(record['T_body_face_r_wrist'])
            if not np.allclose(G,stored,atol=1e-10,rtol=0):
                raise ValueError('Recomputed measured FK disagrees with captured wrist pose')
            fk_errors.append(pose_error(G,stored))
            speed = float(np.max(np.abs(vector(record['observed_velocity_rad_s'],14,'arm velocity')[7:])))
            speeds.append(speed)
            base = dict(id=sample['id'],use=sample['use'],camera_id=eye,image=row['image'],
                        image_sha256=record['sha256'],observed_q_rad=q.tolist(),
                        maximum_right_joint_speed_rad_s=speed,
                        exposure_monotonic_ns_estimate=record['exposure_monotonic_ns_estimate'])
            if not row.get('pose_valid'):
                excluded.append({**base,'reason':'no_complete_grid' if not row['detected'] else 'image_pose_failed'})
                continue
            pixels = np.asarray(row['corners_xy_px'],float)
            if pixels.shape != (88,2) or not np.isfinite(pixels).all():
                raise ValueError('Invalid observed corner array')
            rows.append({**base,'G':G,'C':from_vector(np.array(row['pose_rvec_t_m'])),
                         'pixels':pixels,'intrinsic_only_rms_px':row['rms_px']})
    audit = {
        'source':'measured observed_q_rad; never desired_arm_q_rad',
        'joint_names':list(ARM_NAMES),'waist_motor_data_used':False,
        'feedback_semantics':manifest['robot_feedback_timestamp_semantics'],
        'fk_stored_max_translation_difference_mm':max(e['translation_mm'] for e in fk_errors),
        'fk_stored_max_rotation_difference_deg':max(e['rotation_deg'] for e in fk_errors),
        'maximum_right_joint_speed_rad_s':max(speeds),'maximum_feedback_bracket_ms':max(gaps),
        'input_sha256':{name:digest(dataset/name) for name in ('dataset_manifest.json','samples.jsonl','robot_model.urdf')},
        'verification_sha256':{name:digest(verification/name) for name in ('intrinsics.json','per_image.jsonl','summary.json')},
        'sample_count':len(samples),'excluded_observations':excluded,
    }
    return rows,cameras,points,intrinsic_data,audit
