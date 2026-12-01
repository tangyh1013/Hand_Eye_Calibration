# 头部与底部相机联合外参采集

对应 `sim/Head_Chassis_calibration`：固定底盘、大板和第一腰轴，只运动 `waist_joint2`、`waist_joint3`、`body_face_joint`。双臂保持 pose2，应用仅注册 `waist` 控制器。采集后离线联合求外参，运行中不求解内外参。

实现参考本机 SDK 的 `example/real/sw1_base_waist_control_demo.py` 与 `example/cfg/sw1v2_base_waist_control_config.json`，通过 `AdvancedWaistController.set_positions` 和 `Robot.add_control_loop`，200 Hz 回放五次平滑轨迹，保留 SDK 的力矩、重力补偿、IMU、驱动状态及固件 Hold 保护。

## 启动条件

- 整机已在 pose2：腰部约 `[0.6, -0.7, 0, 0] rad`，双臂 14 个关节约为零。此入口不从任意姿态归零；不符合条件就退出。
- 第一腰轴须在 `0.6 ± 0.005 rad` 内；目标锁定为**启动实测值**，不强制拉到 0.6。其余三轴启动偏差不超过 0.03 rad。
- Q12-800-60：800×600 mm，60 mm 方格，11×8 内角点。板下边缘着地，位于 `base_link` 前方约 1.25 m，向后倾斜 10°，整个采集过程不能改变板位。仿真位置只是摆放参考。
- 底盘固定；运行中监测底盘 8 个编码器及双臂偏离 pose2。编码器监控无法发现轮子不转但整机滑动的情况。
- 四路须支持 1632×1264、60 Hz。SDK 使用 `EnoS1` 相机目录，解析 `/dev/video_head_forward_left`、`/dev/video_head_forward_right`、`/dev/video_chassis_left`、`/dev/video_chassis_right`，不硬编码 sensor ID。

SDK 仍通过整机 `rt/lowcmd` 和固件 Hold 管理启停；未注册的底盘/双臂槽位沿用 SDK 保持逻辑。“只控制腰部”指应用仅更新腰部控制器，不表示底层整机报文没有其他电机字段。

## 本机启动

默认离线检查，不打开相机、DDS 或电机：

```bash
cd /home/tang/Project/Hand_Eye_Calibration
/home/tang/Project/Stark/stark_sdk_py/.venv/bin/python \
  real/Head_Chassis_calibration/head_chassis_sim_to_real.py eth0 --dry-run --speed 0.5
```

实物按上述条件放置后的真机命令：

```bash
cd /home/tang/Project/Hand_Eye_Calibration
/home/tang/Project/Stark/stark_sdk_py/.venv/bin/python \
  real/Head_Chassis_calibration/head_chassis_sim_to_real.py eth0 --execute --speed 0.5
```

48 个停点（40 拟合、8 留出验证），每点连续稳定 2 秒，选停稳满 1 秒后的四路曝光：最多延后 100 ms，四路时间差不超过 20 ms。位置到位门限 0.01 rad，位置差分速度门限 0.03 rad/s。写盘完成才继续，最终返回 pose2，第一轴保持启动值。`--speed` 范围 `(0,1]`，不缩放停留时间；0.5 时名义时长约 269 秒，另加启动、停稳及写盘等待。

满 2 秒后从缓存取满 1 秒时的图，每路保存一张。这不是硬件同步触发，各路曝光时间独立保存。SDK 实时调度环境检查照常执行，不自动提权或绕过。Ctrl+C、反馈异常、相机断流或写盘失败会执行 SDK 关闭流程；未完成的数据集保留已写入的停点。

## 输出与离线使用

所有产物在 `output/real/Head_Chassis_calibration/head_chassis_real_<UTC时间>/`；终端 `[output]` 显示绝对路径。`--output` 只接受工程 `output/` 下的新目录。

| 文件 | 内容 |
| --- | --- |
| `images/<camera_id>/<点号>_<fit或validation>.png` | 每路 48 张、共 192 张原生无损图，无应用层缩放、裁剪、去畸变 |
| `samples.jsonl`、`points/*.json` | 曝光时间、图像哈希、曝光配对实测腰角/速度/力矩、时间插值证据及 FK |
| `feedback/*.json` | 停点附近腰部反馈历史，供离线时间对齐检查 |
| `capture_events.jsonl` | 停稳事件、期望/实测腰角、驱动/温度及底盘/双臂只读检查 |
| `dataset_manifest.json` | 板角点三维坐标、坐标系、相机模式和采集完整性 |
| `robot_model.urdf`、`capture_code/`、配置及轨迹 JSON | 本次模型、代码、控制配置、轨迹快照及哈希 |
| `coverage/coverage_four.png` | 四路 2×2 覆盖率图 |
| `coverage/*_detection_check.png` | 各路角点检测检查图 |
| `coverage/coverage_report.json`、`detections.jsonl` | 覆盖率、检测数、四路同时检测成功的拟合点数 |
| `run_report.json` | 执行结果；离线回放标记 dry_run，不生成伪实拍图 |

每张图保存由**曝光配对实测腰角**计算的 `T_base_body_face`、`T_base_waist_link1`。腰部运动时头相机到底相机的相对外参并非常量，后续标定须包含这条运动链。正式 K/D、相机安装外参及真机板位留给离线步骤，没有将仿真值当作实测值。

覆盖率仅累积拟合图的内角点凸包，验证图独立留出。手上小板具有相同角点数，后处理最多搜索三块板并选择画面面积最大的一块，拟合前应检查检测图。底部相机与大板固定，其覆盖率不会随腰部动作扩张。

采集完自动生成覆盖率，亦可单独重算（不连接机器人）：

```bash
python -m real.Head_Chassis_calibration.coverage \
  output/real/Head_Chassis_calibration/<本次采集目录> --workers 4
```

固定轨迹位于 `plans/Head_Chassis_calibration/waist_joint_extrinsics/trajectory.json` 及其 SHA256，不依赖 `sim`、MuJoCo 或 `output/sim`。改变模型/轨迹后需重新仿真验证，再执行 `python -m real.Head_Chassis_calibration.plan <仿真trajectory.json>` 导出，不能只改哈希规避检查。

离线测试：`python -m pytest -q real/Head_Chassis_calibration`。此次开发仅本地离线验证，未发送真机控制指令。
