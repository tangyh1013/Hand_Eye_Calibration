"""Offline head-camera extrinsics followed immediately by held-out validation."""

from pathlib import Path
import sys

if __package__ in (None,''):
    sys.path.insert(0,str(Path(__file__).resolve().parents[2]))

import argparse
from datetime import datetime, timezone
import json
import shutil

import cv2
import numpy as np
import scipy

from Offline_calibration.geometry import inverse
from Offline_calibration.verify_intrinsics.read_eeprom import digest
from Offline_calibration.head_camera_extrinsics.data import load_observations
from Offline_calibration.head_camera_extrinsics.evaluate import evaluate, stereo_check, stereo_image_check
from Offline_calibration.head_camera_extrinsics.solver import EYES, fit_extrinsics


def write_json(path,value):
    Path(path).write_text(json.dumps(value,indent=2,allow_nan=False)+'\n')


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--dataset',type=Path,required=True)
    parser.add_argument('--intrinsics-verification',type=Path,required=True,
                        help='Verified fixed-Mei output containing intrinsics.json and per_image.jsonl')
    parser.add_argument('--output',type=Path)
    args=parser.parse_args()
    rows,cameras,points,intrinsics,audit=load_observations(args.dataset,args.intrinsics_verification)
    for eye in EYES:
        counts={use:sum(r['camera_id']==eye and r['use']==use for r in rows)
                for use in ('fit','validation')}
        if counts['fit']<31 or counts['validation']<6:
            raise ValueError(f'{eye}: need >=31 fit and >=6 independently reserved validation views')
        print(f'[observations] {eye}: {counts}',flush=True)
    output=(args.output or Path(__file__).resolve().parents[2]/'output/Offline_calibration/head_camera_extrinsics'/
            datetime.now(timezone.utc).strftime('head_%Y%m%dT%H%M%S_%fZ')).resolve()
    output.mkdir(parents=True,exist_ok=False)
    print(f'[output] {output}',flush=True)
    X,Y,diagnostics=fit_extrinsics(rows,cameras,points)
    print(f"[fit] fixed 18-parameter camera/mount model; RMS {diagnostics['fit_pixel_rms']:.6f} px",flush=True)
    code_files=list(Path(__file__).parent.glob('*.py'))+[
        Path(__file__).parents[1]/'geometry.py',Path(__file__).parents[1]/'verify_intrinsics/mei.py',
        Path(__file__).parents[2]/'real/common/motion.py',
        Path(__file__).parents[2]/'real/common/capture_feedback.py']
    root=Path(__file__).resolve().parents[2]
    solution={
        'format':'sw1_head_camera_extrinsics_mei_v1','created_utc':datetime.now(timezone.utc).isoformat(),
        'dataset':str(args.dataset.resolve()),'intrinsics_verification':str(args.intrinsics_verification.resolve()),
        'reference_frame':'body_face','gripper_frame':'r_wrist',
        'optical_axes':'X right, Y down, Z forward',
        'convention':'T_A_B maps B coordinates into A; translations in metres; rotations right-handed',
        'equation':'T_body_face_camera @ T_camera_board_i = T_body_face_r_wrist_i @ T_r_wrist_board',
        'intrinsics_fixed':True,'robot_joint_offsets_fitted':False,'waist_motor_data_used':False,
        'board_frame':'First inner corner; 11x8, 6 mm. Unmarked checkerboard indexing is fixed by fitting data; four equivalent index conventions.',
        'board_object_points_m':points.tolist(),'T_r_wrist_board':Y.tolist(),
        'T_board_r_wrist':inverse(Y).tolist(),
        'cameras':{eye:{'T_body_face_camera':X[eye].tolist(),
                        'T_camera_body_face':inverse(X[eye]).tolist(),
                        'intrinsics':intrinsics['cameras'][eye]} for eye in EYES},
        'fit':diagnostics,'input_audit':audit,
        'versions':{'numpy':np.__version__,'scipy':scipy.__version__,'opencv':cv2.__version__},
        'code_sha256':{str(p.relative_to(root)):digest(p) for p in code_files if not p.name.startswith('test_')},
    }
    # Save/freeze all parameters before any held-out metric is computed.
    write_json(output/'extrinsics.json',solution)
    records,stats=evaluate(rows,cameras,points,X,Y,audit)
    summary={
        'format':'sw1_frozen_head_extrinsics_validation_v1','dataset':solution['dataset'],
        'extrinsics_sha256':digest(output/'extrinsics.json'),
        'validation_method':'Only FK and frozen camera/mount transforms predict pixels; no per-validation-image continuous pose fitting',
        'checkerboard_correspondence':'Only four discrete unmarked-grid index permutations; selected per image, recorded explicitly',
        'fit_use':'Original fit-labelled views only','holdout_use':'Original validation-labelled views only',
        'pixels':'Original 1632x1264 pixels; Euclidean 2D RMS; all detected corners retained',
        'board_consistency':'Image-PnP versus measured-FK board centre/orientation; diagnostic, not external 3D ground truth',
        'limits':'Effective extrinsics relative to recorded URDF and encoder zero. Residuals include robot kinematic/rigidity/timing errors. No absolute metrology or full-FOV certification.',
        'status':'evaluated_with_detection_failures' if audit['excluded_observations'] else 'evaluated_all_images',
        'cameras':stats,'stereo':stereo_check(X,intrinsics),
        'excluded_observations':audit['excluded_observations'],
    }
    stereo_images=stereo_image_check(records,cameras,points,summary['stereo'])
    summary['stereo_image_crosscheck']={k:v for k,v in stereo_images.items() if k!='per_image'}
    write_json(output/'stereo_image_validation.json',stereo_images)
    write_json(output/'validation_summary.json',summary)
    with (output/'per_image.jsonl').open('w') as handle:
        for record in records:handle.write(json.dumps(record,allow_nan=False)+'\n')
    shutil.copy2(args.intrinsics_verification/'intrinsics.json',output/'intrinsics.json')
    from Offline_calibration.head_camera_extrinsics.report import write_reports
    write_reports(args.dataset,output,solution,summary,records,stereo_images)
    for eye in EYES:
        stat=stats[eye]['validation']
        print(f"[held-out] {eye}: {stat['evaluated_images']}/{stat['saved_images']} images; "
              f"RMS={stat['pixel_error']['rms_px']:.6f} px; P95={stat['pixel_error']['p95_px']:.6f} px; "
              f"board centre RMS={stat['board_center_consistency']['rms']:.6f} mm",flush=True)
    print(f"[stereo] {summary['stereo']['difference_from_factory']}",flush=True)
    print(f'[done] {output}',flush=True)


if __name__=='__main__':
    main()
