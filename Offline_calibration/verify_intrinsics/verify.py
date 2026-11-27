"""Verify fixed EEPROM Mei intrinsics against a completed native head dataset."""

from pathlib import Path
import sys

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

import argparse
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
import json
import shutil

import cv2
import numpy as np
import scipy

from Offline_calibration.verify_intrinsics.mei import MeiCamera, validate_view
from Offline_calibration.verify_intrinsics.read_eeprom import CAMERAS, digest, export_eeprom
from real.common.image_coverage import detect_image


def error_statistics(values):
    values = np.asarray(values, float)
    if values.size == 0:
        return None
    return {"count": int(values.size), "rms_px": float(np.sqrt(np.mean(values**2))),
            "mean_px": float(values.mean()), "median_px": float(np.median(values)),
            "p95_px": float(np.percentile(values, 95)), "max_px": float(values.max())}


def summarize(rows, cameras):
    result = {}
    for name, camera in cameras.items():
        all_rows = [r for r in rows if r['camera_id'] == name]
        valid = [r for r in all_rows if r.get('pose_valid')]
        width, height = camera.image_size
        coverage = np.zeros((height, width), np.uint8)
        all_coverage = np.zeros_like(coverage)
        splits = {}
        for use in ('fit', 'validation'):
            selected = [r for r in valid if r['use'] == use]
            splits[use] = {"saved_images": sum(r['use'] == use for r in all_rows),
                "evaluated_images": len(selected),
                "reprojection": error_statistics([x for r in selected for x in r['errors_px']]),
                "heldout_corners": error_statistics([x for r in selected for x in r['holdout_errors_px']])}
        for row in valid:
            hull = cv2.convexHull(np.asarray(row['corners_xy_px'], np.float32))
            hull = np.rint(hull).astype(np.int32)
            cv2.fillConvexPoly(all_coverage, hull, 1)
            if row['use'] == 'fit':
                cv2.fillConvexPoly(coverage, hull, 1)
        result[name] = {
            "saved_images": len(all_rows), "detected_images": sum(r['detected'] for r in all_rows),
            "evaluated_images": len(valid),
            "detection_failed_ids": [r['id'] for r in all_rows if not r['detected']],
            "pose_failed_ids": [r['id'] for r in all_rows if r['detected'] and not r.get('pose_valid')],
            "reprojection": error_statistics([x for r in valid for x in r['errors_px']]),
            "heldout_corners": error_statistics([x for r in valid for x in r['holdout_errors_px']]),
            "per_image_rms": error_statistics([r['rms_px'] for r in valid]),
            "per_image_heldout_rms": error_statistics([r['holdout_rms_px'] for r in valid]),
            "images_heldout_rms_over_1px": [r['id'] for r in valid if r['holdout_rms_px'] > 1.0],
            "fit_corner_hull_union_percent": float(coverage.mean()*100), "splits": splits,
            "all_corner_hull_union_percent": float(all_coverage.mean()*100),
            "K": camera.K.tolist(), "D": camera.D.tolist(), "D_order": ['k1','k2','p1','p2'],
            "xi": camera.xi, "image_size": list(camera.image_size),
        }
    return result


def validate_dataset(dataset, intrinsics, output, workers=4):
    dataset, output = Path(dataset).resolve(), Path(output).resolve()
    if intrinsics['format'] != 'sw1_factory_mei_intrinsics_v1' or set(intrinsics['cameras']) != set(CAMERAS):
        raise ValueError('Expected factory Mei intrinsics for both forward head cameras')
    manifest = json.loads((dataset/'dataset_manifest.json').read_text())
    run_report = json.loads((dataset/'run_report.json').read_text())
    if not run_report.get('collection_completed') or run_report.get('mode') != 'real':
        raise ValueError('Dataset must be a completed real camera collection')
    board = manifest['board']; pattern = tuple(board['inner_corners_xy'])
    if pattern != (11,8) or board['square_size_m'] != 0.006:
        raise ValueError('Expected Q12-100-6 with 11x8 inner corners, 6 mm cells')
    x,y = np.meshgrid(np.arange(11)*0.006, np.arange(8)*0.006)
    objects = np.c_[x.ravel(),y.ravel(),np.zeros(88)]
    if not np.allclose(objects,board['object_points_m'],atol=1e-12,rtol=0):
        raise ValueError('Board coordinates disagree with grid dimensions')
    samples = [json.loads(line) for line in (dataset/'samples.jsonl').read_text().splitlines() if line.strip()]
    if len({s['id'] for s in samples}) != len(samples) or len(samples) != run_report['image_pairs_written']:
        raise ValueError('Duplicate/missing capture samples')
    cameras = {name:MeiCamera.from_record(intrinsics['cameras'][name]) for name in CAMERAS}
    bindings = {c['stream_id']:c['sensor_id'] for c in manifest['camera_startup']['resolved_argus_configs']}
    if any(bindings[name] != intrinsics['cameras'][name]['sensor_id'] for name in CAMERAS):
        raise ValueError('EEPROM sensor mapping differs from the captured camera mapping')
    sizes = {c['id']:(c['width'],c['height']) for c in manifest['camera_config']['cameras']}
    tasks = []
    for sample in samples:
        if sample['use'] not in ('fit','validation') or set(sample['cameras']) != set(CAMERAS):
            raise ValueError('Invalid capture split or missing camera')
        for name in CAMERAS:
            record = sample['cameras'][name]
            (dataset/record['image']).resolve().relative_to(dataset)
            if sizes[name] != cameras[name].image_size or (record['width'],record['height']) != sizes[name]:
                raise ValueError('EEPROM/image mode mismatch; implicit resizing is prohibited')
            tasks.append((dataset,sample['id'],sample['use'],name,record,sizes[name]))
    cv2.setNumThreads(1)
    rows=[]
    with ThreadPoolExecutor(max_workers=workers) as pool:
        for i,row in enumerate(pool.map(detect_image,tasks),1):
            row['pose_valid'] = False
            if row['detected']:
                try:
                    row.update(validate_view(cameras[row['camera_id']],objects,np.array(row['corners_xy_px']),pattern))
                    row['pose_valid']=True
                except (ValueError,cv2.error) as exc:
                    row.update(pose_valid=False,pose_failure=str(exc))
            rows.append(row)
            if i % 12 == 0 or i == len(tasks):
                print(f'[verify] {i}/{len(tasks)} native images checked',flush=True)
    with (output/'per_image.jsonl').open('x') as handle:
        for row in rows: handle.write(json.dumps(row,allow_nan=False)+'\n')
    summary={
        'format':'sw1_fixed_mei_intrinsics_verification_v1',
        'created_utc':datetime.now(timezone.utc).isoformat(), 'dataset':str(dataset),
        'intrinsics_fixed':True,'intrinsics_recalibrated':False,'robot_extrinsics_solved':False,
        'method':'Mei projection; per-image six-DOF board pose only; no outlier removal',
        'heldout_method':'Pose estimated from 44 even-parity corners; error on 44 odd-parity corners',
        'metric':'Euclidean 2D pixel error; RMS=sqrt(mean(du^2+dv^2)), not per-axis RMS',
        'limit':'Consistency on detected-board regions only; poses fitted from image pixels; not independent 3D metrology or full-field certification',
        'image_processing':manifest['image_processing'],'isp_rectification_status':manifest.get('isp_rectification_status','unknown'),
        'sample_count':len(samples),'pattern':list(pattern),'square_size_m':0.006,
        'versions':{'opencv':cv2.__version__,'numpy':np.__version__,'scipy':scipy.__version__},
        'input_sha256':{name:digest(dataset/name) for name in ('dataset_manifest.json','samples.jsonl','run_report.json')},
        'intrinsics_sha256':digest(output/'intrinsics.json'),
        'code_sha256':{p.name:digest(p) for p in Path(__file__).parent.glob('*.py') if not p.name.startswith('test_')},
        'detector_source_sha256':digest(Path(__file__).parents[2]/'real/common/image_coverage.py'),
        'cameras':summarize(rows,cameras),
    }
    summary['status']='complete' if all(c['evaluated_images']==c['saved_images'] for c in summary['cameras'].values()) else 'partial_detection_or_pose_failure'
    (output/'summary.json').write_text(json.dumps(summary,indent=2,allow_nan=False)+'\n')
    return summary,rows,cameras


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--dataset',type=Path,required=True)
    source=parser.add_mutually_exclusive_group(required=True)
    source.add_argument('--read-eeprom',action='store_true',help='Read-only SDK EEPROM export; no camera capture or robot connection')
    source.add_argument('--intrinsics',type=Path,help='Previously exported intrinsics.json; entirely offline')
    parser.add_argument('--output',type=Path,help='New directory; defaults under project output/Offline_calibration/verify_intrinsics')
    parser.add_argument('--workers',type=int,default=4)
    args=parser.parse_args()
    if not 1<=args.workers<=16: parser.error('--workers must be in 1..16')
    output=(args.output or Path(__file__).resolve().parents[2]/'output/Offline_calibration/verify_intrinsics'/datetime.now(timezone.utc).strftime('head_%Y%m%dT%H%M%S_%fZ')).resolve()
    output.mkdir(parents=True,exist_ok=False)
    print(f'[output] {output}',flush=True)
    if args.read_eeprom:
        intrinsics=export_eeprom(args.dataset,output)
    else:
        intrinsics=json.loads(args.intrinsics.read_text())
        shutil.copy2(args.intrinsics,output/'intrinsics.json')
        for record in intrinsics['cameras'].values():
            raw=args.intrinsics.parent/record['raw_file']
            if digest(raw)!=record['raw_sha256']: raise ValueError('EEPROM snapshot checksum mismatch')
            shutil.copy2(raw,output/raw.name)
    summary,rows,cameras=validate_dataset(args.dataset,intrinsics,output,args.workers)
    from Offline_calibration.verify_intrinsics.report import write_reports
    write_reports(args.dataset,output,summary,rows,cameras)
    print(json.dumps(summary['cameras'],indent=2),flush=True)
    print(f'[done] {output}',flush=True)


if __name__=='__main__':
    main()
