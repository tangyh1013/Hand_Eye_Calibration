"""Persist calibration inputs, accepted sample PNGs and final fit/export artifacts."""
import shutil
from pathlib import Path
from .frame_contract import resolve, station_id


def observation(record):
    return dict({k:record[k] for k in ('id','board_id','split','q_rad')},
                station_id=station_id(record),
                **{k:record[k] for k in ('source_domain','stationary_window_ns','station_odometry_diagnostic','capture_quality','replaces_planned_id') if k in record},
                cameras={name:{k:camera[k] for k in ('accepted','object_points','pixels','native_pixels','sensor_timestamp_us','exposure_monotonic_ns','q_rad','joint_clock','corner_quality') if k in camera}
                         for name,camera in record['cameras'].items()})


def nominal(record):
    keys=('rectified_K','native_intrinsics','cameras','camera_parents','camera_chain_depths','chain','camera_order')
    return dict({key:record[key] for key in keys if key in record},frame_contract=resolve(record))


def _remove(path):
    if path.is_dir() and not path.is_symlink():shutil.rmtree(path)
    else:path.unlink(missing_ok=True)


def finish_session(directory, *, state=None):
    """Call only on this Session's newly-created directory after owners stop.

    No recursive scan of prior sessions or regression archives. Do not follow
    scene symlinks into the shared model/assets directories.
    """
    directory=Path(directory)
    if state != 'complete':
        return  # Failure/cancel/unknown: retain original evidence, never guess success.
    keep={'dataset':{'nominal.json','observations.json','images','raw','hardware.json','factory_intrinsics.json','camera_exposure.json','plan.json','reserve_plan.json','sdk_control_config.json','telemetry','odometry_configuration.json','station_controller.json','move_runtime','move_geometry.json','initial_alignment.json','deadline_diagnostics.json','shutdown.json','move_final_status.json','move_reports.json','physics_ready.json','simulation_intrinsics.json'},
          'fit':{'calibration.json','fit_summary.json','waist_scale_candidates.json'},
          'config':{'front_calibration.json','rear_calibration.json'}}
    for path in directory.iterdir():
        if path.name not in keep or not path.is_dir() or path.is_symlink():
            _remove(path);continue
        for item in path.iterdir():
            if item.name not in keep[path.name]:_remove(item)
    import json
    samples=directory/'dataset/observations.json';images=directory/'dataset/images'
    accepted={str(f['id']):set(f.get('cameras',{})) for f in json.loads(samples.read_text()).get('frames',[])} if samples.exists() else {}
    if images.exists() or images.is_symlink():
        if images.is_symlink():_remove(images)
        else:
            for folder in images.iterdir():
                if folder.name not in accepted or folder.is_symlink() or not folder.is_dir():_remove(folder);continue
                for image in folder.iterdir():
                    if image.is_symlink() or not image.is_file() or image.name not in {n+'.png' for n in accepted[folder.name]}:_remove(image)
    # Simulator needs the expanded nominal while running; project it only after
    # its owner has closed and before the session is retained.
    from .storage import write_json
    import json
    path=directory/'dataset/nominal.json'
    if path.exists():write_json(path,nominal(json.loads(path.read_text())))
