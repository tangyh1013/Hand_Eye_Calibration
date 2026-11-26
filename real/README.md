# 相机标定真机入口

| 目录 | 用途 |
| --- | --- |
| [Head_calibration](Head_calibration/README.md) | 头部相机观察右手小板：双臂先回 pose2，随后左臂保持、右臂标定，每点停留 2 秒 |
| [Wrist_calibration](Wrist_calibration/README.md) | 腕部相机观察固定大板，双臂轨迹 |
| [common](common/README.md) | 两套任务共用的运动执行、反馈保护、计时、日志和 IMU 读取 |

仿真分别位于 `../sim/Head_calibration/` 和 `../sim/Wrist_calibration/`。目录迁移保留既有轨迹与采集记录；历史运行快照中的原路径和哈希不改写。
