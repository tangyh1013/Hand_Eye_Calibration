# 标定任务公共控制

`Head_calibration`、`Wrist_calibration`、`Head_Chassis_calibration` 共用本目录。公共层不导入任务入口或规划器；任务通过校验后的 plan 提供控制关节、限位、速度、到位容差和停留时间。双臂任务使用公共 `execute` 并传入归零预检函数，腰部任务使用自己的 SDK 回调及启停流程。

| 文件 | 职责 |
| --- | --- |
| `paths.py` | 工程根目录下 `plans/` 的固定执行输入路径，不依赖 `output/` |
| `motion.py` | 运动数据、五次插值、归零计时、URDF 正运动学、控制器与 bridge 配置校验 |
| `runtime.py` | 反馈新鲜度、驱动、力矩、温度、跟随误差检查，以及连续稳定停留计时 |
| `replay.py` | 离线回放、SDK 启停、200 Hz 控制循环、遥测、异步停点记录和异常收尾 |
| `capture_feedback.py` | 按关节组记录反馈历史和时间插值，默认双臂，也支持四轴腰部 |
| `argus_frames.py` | 多路原生 Argus 图像缓存及曝光时间映射，共用于头部双目与头部/底部四目 |
| `camera_process.py` | 相机子进程生命周期、心跳及选帧请求 |
| `native_images.py` | 原生图像校验、PNG 保存与哈希 |
| `image_coverage.py` | 从实拍检测角点，按相机统计拟合图覆盖 |
| `body_imu_observer.py` | 只读机身 IMU，按任务需要只读检查固定左臂；不创建控制 writer |

各任务分别保留自己的入口、配置、轨迹转换及预检：

- [头部相机](../Head_calibration/README.md)：双臂启动回 pose2，随后左臂零位保持、右手持板标定，每点连续稳定 2 秒；保留 J6 正向 +22° 临时规划上限。
- [腕部相机](../Wrist_calibration/README.md)：双腕观察固定大板，使用双臂配置；新外参入口每侧 40 拟合 + 8 验证，2 秒稳定后完成一次原生图像记录。
- [头部/底部联合](../Head_Chassis_calibration/README.md)：只注册四轴腰部控制器，第一轴保持实测启动值，上部三轴运动；四路原生采集、实测腰部 FK 和只读底盘/双臂监控。

SDK 固件 Hold、过载保护、启动实测姿态接管和异常停止顺序沿用原实现。公共数据与日志层依据 `plan.groups` 决定关节范围。原头部/腕部双臂入口仍不注册腰部控制器、不读取腰部电机或下发腰部运动目标；新增头部/底部联合入口独立控制腰部。SDK 整机 Hold 的作用范围保持原样。

头部任务与新版腕部外参任务设置 `capture_reference_frame="body_face"`，只保存末端相对躯干的 FK，并设置 `record_raw_telemetry=False` 关闭整机原始包及 SDK 默认遥测。采集器通过 `observe_feedback` 接收非阻塞反馈快照，在 `process_capture` 后台回调中选图、配对和保存；这些文件 IO 不在控制循环内执行。旧腕部 `sim_to_real.py` 入口保留原来的基座参考坐标和遥测设置。相机媒体后端由各任务实现，共用进程管理、反馈历史、PNG 输出和覆盖率统计。

在 SDK Python 环境中，从项目根目录验证两套任务及共用实现：

```bash
python -m pytest -q real
```

测试使用离线数据、假控制器和原生 bridge 帧检查，不连接真机。公共模块不是直接运行入口，执行命令见各任务的 README。
