# 前向四相机联合外参采集

采用 `eno-navigation-cpp` 的 front 方案（commit `7e20df4110b5200cdb32963c2590cd4d05d758ac`）：12 个底盘站位 × 8 个腰姿 = 96 个停点，72 拟合、24 留出验证。原始输入及 SHA256 在 `plans/Head_Chassis_calibration/front_joint_extrinsics/`。

这是独立的相机标定流程，不需要导航工程、MINCO 库或 `calibration-models-v1.tar.gz`。仿真使用本机 SDK URDF。默认真机入口 `head_chassis_sim_to_real.py` 已切换到新方案；旧 48 点辅助函数仅保留给历史数据测试。

## 运动与摆放

- 应用注册 SDK 的 `mobile_base` 和 `waist` 控制器，共用 200 Hz 回调；全部四个腰轴运动。双臂已在 pose2，运行中只读检查其位置。
- 腰部起点为 `[0.6,-0.7,0,0] rad`，允许启动偏差 0.03 rad。不执行任意初始姿态归零。每个目标采用五次插值，上限 0.15 rad/s、0.30 rad/s²，保留 SDK 重力、力矩和固件 Hold 保护。
- 标定板 Q12-800-60，800×600 mm、60 mm 格宽、11×8 内角点。按参考方案**竖直放置**，下边缘着地，整段采集板不移动。
- 仿真板中心世界坐标 `[2.2,0.1,0.3] m`，印刷面朝向 -X；第一站底盘 `base_link` 为 `[0.4,-0.2,-12°]`。以板法向距离/横向偏移/偏航表示，第一站为 `(1.8 m,-0.3 m,-12°)`。需先按仿真摆好起点。
- 后续站位完整沿用参考数值：距离 1.8/2.1 m，横向 -0.3/+0.3 m，偏航 -12/0/+12°。底盘结束后留在最后一站，腰部回 pose2。
- **本地执行适配**：当前 SDK 没有参考工程的导航里程计接口，因此使用实测轮速积分和 `set_twist` 低速相对站位控制，线速度/角速度分别不超过 `0.08 m/s / 0.08 rad/s × speed`，保留 SDK 转向限位和转向先行保护。没有采用参考工程的 MINCO 行驶器和视觉起点自动对齐。轨迹站位与腰姿一致，行驶时间不与参考项目逐毫秒一致。
- 到站后四轮逐渐转到 X 形驻车角，轮速为零，才开始腰部采集。每站监测轮式漂移和底部图像估计的板位漂移（2 mm / 0.002 rad），越界退出。轮式估计只用于换站，离线求解每站的板位是独立未知量。

SDK 仍使用整机 rt/lowcmd 与 Hold 启停。应用没有注册双臂控制器，但底层报文仍可能含 SDK 保持其他槽位的字段。

## 相机绑定必须先补齐

四路逻辑角色：`chassis_front_left/right`、`head_front_left/right`；前者固定在参考模型的 `chassis_base`，后者在 `body_face`。

**参考工程把 SDK `chassis_left/right` 定义为后向相机，不能复用为前向。** 原始 `hardware.json` 中两个前向底盘通道仍为 null。当前 `--execute` 会在打开设备前明确拒绝这个配置。需在实际前向设备可用的 SDK 分支中确认物理通道，再提供配置文件：

1. 复制 `plans/Head_Chassis_calibration/front_joint_extrinsics/hardware.json` 到本地配置文件。
2. 只在确认实物前向镜头后填写 `camera_ids.chassis_front_left/right`，头部默认映射 `head_forward_left/right`。
3. 加入 `"front_channels_verified": true`。保留原生 1632×1264、30 Hz 和 10000 µs 最大曝光差。

代码不硬编码 sensor ID，不会自动把后向画面当作前向画面。本次仅本地离线验证，未连接或运动真机。

## 启动

```bash
cd /home/tang/Project/Hand_Eye_Calibration
/home/tang/Project/Stark/stark_sdk_py/.venv/bin/python \
  real/Head_Chassis_calibration/head_chassis_sim_to_real.py eth0 --dry-run --speed 0.5
```

完成相机绑定、起点摆放，整机已处于 pose2 后：

```bash
/home/tang/Project/Stark/stark_sdk_py/.venv/bin/python \
  /home/tang/Project/Hand_Eye_Calibration/real/Head_Chassis_calibration/head_chassis_sim_to_real.py \
  eth0 --execute --speed 0.5 --camera-config /绝对路径/front_hardware.json
```

`--speed` 为 `(0,1]`，不缩放停留时间。每个点连续稳定至少 2 秒，在满 2 秒后从相机缓存保存稳定后 `[1.0,1.1] s` 内最早的四路曝光簇，时间差最多 10 ms。每路每点一张，共 384 张。它不是硬件同步触发；各路曝光与 SDK 主机反馈时间分别保存，静止门限补充检查。保存、角点检测和站内板位检查通过后才进入下个点，处理耗时会延长停留。

## 输出与离线标定

所有产物在 `output/real/Head_Chassis_calibration/front_real_<UTC时间>/`，终端打印绝对路径。

| 文件 | 用途 |
| --- | --- |
| `images/<逻辑相机名>/000.png` 等 | 原生 1632×1264 无损图片，无应用层裁剪、缩放或矫正 |
| `samples.jsonl`, `observations.json` | 图片哈希、独立曝光时间、配对实测关节位置/速度/力矩、角点、站位与训练/验证划分 |
| `feedback_windows.jsonl`, `capture_events.jsonl` | 停留窗口的反馈插值证据、原始事件、底盘电机反馈 |
| `nominal.json`, `robot_model.urdf` | 固定内参、实际本机 URDF 的运动链、标称安装位姿 |
| `trajectory.json`, `hardware.json`, 控制配置 | 本次执行配置与参考输入来源 |
| `manifest.json`, `run_report.json` | 完整性、时间戳语义、错误、SDK 运行状态 |
| `coverage.png`, `coverage.json` | 四路全部检测图内角点凸包的累计覆盖率 |

标定时必须读取实测 `q_rad`，而不是计划角度。头部到底盘的相对外参随腰角变化；求解固定的四个相机安装外参及参考方案的 q2/q3 零偏，q1/q4 零偏固定为零以消除相应自由度。

参考输入的 Mei 内参状态为共享同型号参数假设，不等于本次四路独立读取的正式内参。采集时保留原图；若正式内参改变，需要重新从原图矫正和提取角点，不能只替换 K 后复用旧矫正像素。

采集完成后离线标定并输出验证图：

```bash
cd /home/tang/Project/Hand_Eye_Calibration
/home/tang/Project/Stark/stark_sdk_py/.venv/bin/python \
  -m Offline_calibration.head_chassis_extrinsics.report \
  --dataset /home/tang/Project/Hand_Eye_Calibration/output/real/Head_Chassis_calibration/<本次目录>
```

结果位于数据目录的 `fit_<时间>/`，详见 `Offline_calibration/head_chassis_extrinsics/README.md`。真机运行不导入 MuJoCo，不依赖 `output/sim`。几何与图像检查的便携摘要为 `plans/.../validation.json`，模型或参考计划变化后须重新仿真验证。
