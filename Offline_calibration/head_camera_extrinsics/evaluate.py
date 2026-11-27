"""Frozen-extrinsics validation: joint feedback predicts pixels without image pose fitting."""

import numpy as np
from scipy.spatial.transform import Rotation

from Offline_calibration.geometry import inverse, pose_error, pose_vector, transform
from Offline_calibration.verify_intrinsics.verify import error_statistics
from Offline_calibration.head_camera_extrinsics.solver import EYES, choose_order, grid_symmetries, predict


def scalar_statistics(values,unit):
    values = np.asarray(values,float)
    if not len(values):return None
    return {'count':len(values),'unit':unit,'rms':float(np.sqrt(np.mean(values**2))),
            'mean':float(values.mean()),'median':float(np.median(values)),
            'p95':float(np.percentile(values,95)),'max':float(values.max())}


def evaluate(rows,cameras,points,X,Y,audit):
    results=[]
    symmetries=grid_symmetries(points)
    for row in rows:
        eye=row['camera_id']
        predicted=predict([row],cameras[eye],X[eye],Y,points)[0]
        observed,variant=choose_order(row['pixels'],predicted)
        errors=np.linalg.norm(predicted-observed,axis=1)
        image_pose=row['C']@symmetries[variant]
        expected_body_board=row['G']@Y
        observed_body_board=X[eye]@image_pose
        center=points.mean(0)
        expected_center=expected_body_board[:3,:3]@center+expected_body_board[:3,3]
        observed_center=observed_body_board[:3,:3]@center+observed_body_board[:3,3]
        center_error=(observed_center-expected_center)*1000
        rotation_error=pose_error(observed_body_board,expected_body_board)['rotation_deg']
        results.append({k:v for k,v in row.items() if k not in ('G','C','pixels')} | {
            'corner_order_variant':variant,'T_body_face_r_wrist':row['G'].tolist(),
            'T_camera_board_from_image':image_pose.tolist(),
            'T_camera_board_predicted':(inverse(X[eye])@expected_body_board).tolist(),
            'observed_corners_px':observed.tolist(),'predicted_corners_px':predicted.tolist(),
            'pixel_errors_px':errors.tolist(),'rms_px':float(np.sqrt(np.mean(errors**2))),
            'board_center_difference_body_mm':center_error.tolist(),
            'board_center_error_mm':float(np.linalg.norm(center_error)),
            'board_rotation_error_deg':rotation_error})
    summary={}
    for eye in EYES:
        summary[eye]={}
        for use in ('fit','validation'):
            selected=[r for r in results if r['camera_id']==eye and r['use']==use]
            excluded=[r for r in audit['excluded_observations'] if r['camera_id']==eye and r['use']==use]
            summary[eye][use]={
                'evaluated_images':len(selected),'saved_images':len(selected)+len(excluded),
                'excluded_ids':[r['id'] for r in excluded],
                'pixel_error':error_statistics([e for r in selected for e in r['pixel_errors_px']]),
                'per_image_rms':scalar_statistics([r['rms_px'] for r in selected],'px'),
                'board_center_consistency':scalar_statistics([r['board_center_error_mm'] for r in selected],'mm'),
                'board_rotation_consistency':scalar_statistics([r['board_rotation_error_deg'] for r in selected],'deg')}
    return results,summary


def stereo_check(X,intrinsics):
    measured=inverse(X[EYES[0]])@X[EYES[1]]
    native=intrinsics['cameras'][EYES[1]]['native']
    q=np.asarray(native['quat_wxyz'])
    factory=transform(Rotation.from_quat(q[[1,2,3,0]]).as_matrix(),native['translation_m'])
    return {'convention':'p_left = T_left_right @ p_right',
            'factory_stereo_used_as_fitting_constraint':False,
            'T_left_right':measured.tolist(),'T_left_right_factory':factory.tolist(),
            'baseline_mm':float(np.linalg.norm(measured[:3,3])*1000),
            'factory_baseline_mm':float(np.linalg.norm(factory[:3,3])*1000),
            'difference_from_factory':pose_error(measured,factory)}


def stereo_image_check(records,cameras,points,stereo):
    """Cross-project image-PnP into the other camera, with no robot FK/mount.

    This assumes the board is stationary during the recorded exposure skew;
    the actual skew is reported. No parameters are estimated in this check.
    """
    lookup={(r['camera_id'],r['id']):r for r in records}
    rows=[]
    for target in records:
        eye=target['camera_id'];source_eye=EYES[1] if eye==EYES[0] else EYES[0]
        source=lookup.get((source_eye,target['id']))
        if source is None:continue
        row={k:target[k] for k in ('id','use','camera_id','image','observed_corners_px')}
        row['pair_exposure_skew_ms']=abs(target['exposure_monotonic_ns_estimate']-
                                           source['exposure_monotonic_ns_estimate'])/1e6
        C=np.asarray(source['T_camera_board_from_image'])
        for label,field in (('calibrated','T_left_right'),('factory','T_left_right_factory')):
            T=np.asarray(stereo[field])
            if eye==EYES[1]:T=inverse(T)
            prediction=cameras[eye].project(points,pose_vector(T@C))
            error=np.linalg.norm(prediction-np.array(target['observed_corners_px']),axis=1)
            row[label+'_predicted_corners_px']=prediction.tolist()
            row[label+'_errors_px']=error.tolist()
            row[label+'_rms_px']=float(np.sqrt(np.mean(error**2)))
        rows.append(row)
    statistics={}
    for eye in EYES:
        statistics[eye]={}
        for use in ('fit','validation'):
            selected=[r for r in rows if r['camera_id']==eye and r['use']==use]
            statistics[eye][use]={
                'paired_images':len(selected),
                'calibrated':error_statistics([x for r in selected for x in r['calibrated_errors_px']]),
                'factory':error_statistics([x for r in selected for x in r['factory_errors_px']]),
                'maximum_pair_exposure_skew_ms':max([r['pair_exposure_skew_ms'] for r in selected],default=None)}
    return {'method':'Image-PnP in one camera predicts pixels in the other; frozen relative transforms; no robot FK or mount',
            'timing_assumption':'Board stationary during left/right exposure skew; actual skew retained',
            'factory_convention_source':'SDK media/calibration.py: p_left = R(quat_wxyz) @ p_right + translation_m',
            'statistics':statistics,'per_image':rows}
