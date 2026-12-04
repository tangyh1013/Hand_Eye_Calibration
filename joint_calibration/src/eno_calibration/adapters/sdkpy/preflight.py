"""Read-only readiness report: unknown hardware facts are never guessed."""
import json
from pathlib import Path
from ...paths import navigation_root


def require_telemetry():
    """The odometry branch publishes through this public client API even in sim."""
    import stark_telemetry as telemetry
    missing = [name for name in ('configure_default', 'record_odometry')
               if not callable(getattr(telemetry, name, None))]
    if missing:
        raise RuntimeError('TLM客户端与feature/odom_estimator不匹配，缺少 '
                           + ', '.join(missing)
                           + '；请安装stark_telemetry feature/odom的配套客户端后重建SDK')


def inspect(root, group):
    config=json.loads((Path(root)/'configs'/group/'hardware.json').read_text())
    issues=[]; devices={}; intrinsics=None
    try:
        from eno_runtime.data_service import library as data_service_library
        data_service_library()
    except (ImportError, OSError, RuntimeError, AttributeError) as exc:
        issues.append('统一数据服务依赖不可用: '+str(exc))
    ids=list(config['camera_ids'].values())
    try:
        from stark_sdk_py.media.cameras import CameraSet
        if not hasattr(CameraSet,'load_argus_calibrations'):
            issues.append('SDK缺少CameraSet.load_argus_calibrations；需要合入EEPROM读取接口')
        from eno_sdkpy.cameras import camera_library_path
        if any(x is None for x in ids):
            issues.append('当前相机组存在未绑定的物理通道；不得复用相反朝向的相机')
        else:
            cameras=CameraSet.from_dict({'cameras':[dict(id=n,**{k:config[k] for k in ('width','height','fps')}) for n in ids]},config['model'])
            if {s.id for s in cameras.specs}!=set(ids):
                issues.append('SDK机型目录未提供全部四路相机')
            try:
                devices={spec.stream_id:spec.sensor_id for spec in cameras.argus_configs()}
            except (ValueError,RuntimeError,OSError) as exc:
                issues.append(str(exc))
            if len(devices)==4 and len(set(devices.values()))!=4:
                issues.append('相机模块重复指向同一传感器')
        if not Path(camera_library_path()).is_file():
            issues.append('SDK libstk_cam 动态库缺失')
        if len(devices)==4 and hasattr(CameraSet,'load_argus_calibrations'):
            try:
                from .intrinsics import cache_file, resolve
                _, evidence = resolve(config, cache_path=cache_file(group))
                intrinsics = dict(loaded_from=evidence['loaded_from'], cache_file=evidence['cache_file'])
            except (ValueError,RuntimeError,OSError) as exc:
                issues.append('相机内参不可用: '+str(exc))
    except (ImportError, OSError, RuntimeError) as exc:
        issues.append('SDK相机依赖不可用: '+str(exc))
    calibration_issues=[]
    if not issues:
        try:
            from .exposure import require_exposure_support
            require_exposure_support()
        except (ImportError, OSError, RuntimeError) as exc:
            calibration_issues.append('相机手动曝光不可用: '+str(exc))
    try:
        require_telemetry()
        from .motion import source_config, sdk_root
        from stark_sdk_py.robot import Robot
        from stark_sdk_py.control.mobile_base_control.mobile_base_post_processor import MobileBasePostProcessConfig
        cfg=json.loads(source_config().read_text())
        MobileBasePostProcessConfig.from_controller_config(cfg['controllers']['mobile_base'])
        for controller in cfg['controllers'].values():
            if not (sdk_root()/controller['urdf_path']).is_file():
                calibration_issues.append('SDK控制模型缺失')
        if not (navigation_root()/'adapters/sdkpy/build/libautodocking_api.so').is_file():
            calibration_issues.append('MoveToPose原生运行库缺失；请先构建autodocking_api')
    except (ImportError,OSError,ValueError,RuntimeError) as exc:
        calibration_issues.append('SDK运动依赖不可用: '+str(exc))
    return dict(group=group,camera_ids=config['camera_ids'],sensor_ids=devices,intrinsics=intrinsics,
                role_source=config['role_source'],preview_ready=not issues,
                calibration_ready=not issues and not calibration_issues,preview_issues=issues,
                calibration_issues=calibration_issues,hardware_validated=False)
