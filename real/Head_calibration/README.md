# SW1 V2 头部相机标定 sim-to-real

运行产物统一保存在工程根目录的 `output/real/Head_calibration/`，不写入 `real/Head_calibration/`。以下输出路径均相对工程根目录；终端会打印实际绝对路径。

## 外参专用采集：60 拟合 + 12 验证

新增 **`head_extrinsic_capture.py`**，默认读取 `plans/Head_calibration/head_extrinsic_right_20261126/trajectory.json`。只做数据采集，**不要求提供内参，不在运动中或采集结束后求解外参**。正式 K/D 稍后接入离线求解；现有实拍拟合模型只用于轨迹可见性与装配几何预测。

启动时双臂先回 pose2，随后左臂保持零位、右臂执行 72 个拍照点，正常结束回 pose2。腰部电机不注册、不控制、不读取或记录。J6 正向上限 +22°。每点连续稳定满 1 秒后，两路各选一张图，保持原有 2 秒稳定窗口；原生 **1632×1264、60 Hz**，不缩放、不裁切、不做应用层去畸变。

```bash
# 本地离线检查，无机器人或相机访问
/home/tang/Project/Stark/stark_sdk_py/.venv/bin/python \
  /home/tang/Project/Hand_Eye_Calibration/real/Head_calibration/head_extrinsic_capture.py \
  --dry-run --speed 1
```

原速轨迹约 7 分 9 秒，默认 `--speed 0.5` 时约 11 分 54 秒，另加启动回零及稳定等待。运动速度缩放不改变每点 2 秒停留。`--execute` 才会连接相机并控制双臂；输出目录默认 `output/real/Head_calibration/head_extrinsic_right_real_<UTC时间>/`，终端 `[output]` 打印绝对路径。保存在执行机器上，不自动拉回开发机。

122 当前使用 Docker，在宿主机终端执行：

```bash
docker exec -it stark-sdk-py-dev-1 \
  python /root/application_ws/Hand_Eye_Calibration/real/Head_calibration/head_extrinsic_capture.py \
  eth0 --execute --speed 1.0
```

采集目录保存：

- `images/head_forward_left/`、`images/head_forward_right/`：左右各 72 张原生无损 PNG，共 144 张。
- `samples.jsonl`、`points/*.json`：每张图的路径和哈希、原始曝光时间、单调时钟换算、两目曝光差、曝光前后双臂反馈及插值权重、实测关节位置/速度/力矩、对应 `T_body_face_r_wrist`。
- `dataset_manifest.json`：相机模式、时间语义、板型、11×8 内角点、6 mm 格宽、角点物理坐标、拟合/验证标签语义。`camera_intrinsics` 和 `extrinsic_solution` 均留空。
- `robot_model.urdf`、配置及采集代码快照、`source_simulation_trajectory.json`、`capture_events.jsonl`、`run_report.json`：模型与运行追溯信息。模型中的静态腰部几何不是实测腰部数据。
- `coverage/coverage_both.png`、每路热图、`detections.jsonl` 和覆盖统计：结束并关闭控制后在运行机器生成，只累计 60 个拟合点，验证点单列。覆盖检测不计算内参或外参。

后续离线固定正式 K/D，估计两路 `T_body_face_camera` 和共享 `T_r_wrist_board`。关系为 `T_body_face_camera @ T_camera_board_i = T_body_face_r_wrist_i @ T_r_wrist_board`，所有平移单位为米。棋盘安装变换未知，不直接采用仿真装配值；真实角点坐标原点为第一个内角点，区别于仿真板中心。头部和机身需要在一轮采集中保持不变。采集时保留 12 个验证点，离线拟合不使用它们。

原 `head_camera_sim_to_real.py` 默认仍为下面的 117 点轨迹；不会因新文件出现而悄悄改用新轨迹。外参入口复用同一套公共控制、相机采集和记录代码。

## 原 117 点方案：双臂启动回 pose2，随后右手持板标定

入口为 **`head_camera_sim_to_real.py`**，读取 `plans/Head_calibration/head_right_motion_j6_22_replanned_20261126/trajectory.json`，对应 Q12-100-6 掌侧支架及 1632×1264 头部双目仿真。全部 **117 个拍照点（105 拟合 + 12 验证）连续稳定停留至少 2 秒**，移动中不产生采集事件。在 J6 上限内重新搜索、选点、排序并检查连接路径，使用五次插值，正常结束时右臂回到 pose2 零位。

**当前 `--execute` 同时采集两路头部图像**：原生 **1632×1264、60 Hz** 连续读帧，在每点连续稳定满 **1 秒后的第一帧**各保存一张无损 PNG，随后完成原有 2 秒稳定停留。完整运行得到左、右各 117 张，共 234 张。数据全部保存在运行机器；在 Thor 上执行就保存在 Thor，完成后直接在 Thor 生成覆盖率图，不自动传回开发机。`--dry-run` 只作离线回放，不打开相机、不连接机器人。

启动时先保持双臂实测位置，预检两臂共同回零的路径，再平滑回到 pose2（双臂各 7 个关节均为 0 rad）。双臂到位并连续稳定 1 秒后，左臂持续发送零位保持目标，右臂开始 117 点标定轨迹。左臂不必在启动前已经处于 pose2，也不再执行原先的左臂只读启动门禁。

2026-11-26 的原轨迹运行在第 058 点出现 J6 到位超时：目标 +30.12°，实测停在约 +25.37°，最后 5 秒估算力矩为 15.5–16.2 Nm。现场物理原因尚未确认。根据这次记录，**J6 正向临时规划上限设为 +22°**，留出余量；这不是对真实机械限位的测量。当前新轨迹由 109,424 个受限候选重新选出 117 个拍照点，最大 J6 目标为 +21.57°，累计板面覆盖率为左 88.01%、右 88.15%；角点凸包覆盖率另计，为 48.73% / 47.01%。此前删除 14 个超限点的 158 点版本保留供对照。真机入口对全部运动目标及启动回零路径执行此上限，拒绝原始宽范围轨迹；力矩限制和到位容差不变。

如果机器人仍在本次故障的顶住姿态，先按现场既有操作方式检查腕部/支架/线缆并退回无干涉的 pose2，再启动新轨迹。脚本不会从超出临时规划范围的实测起点自动运动。原运行的 50 条成功停点事件和遥测仍保留；它们不等同于已确认采集了 50 张相机图片。

只注册 `left_arm`、`right_arm`。`head_camera_robot_config.json` 指向 `arms_only_busi.yaml`：左臂 SHM 槽 2、电机 12–18；右臂 SHM 槽 3、电机 19–25。标定阶段左臂位置偏离零位超过 0.03 rad 即停止。腰部不注册控制器、不读取电机反馈、不发送控制指令；几何计算仍沿用腰部已在 pose2 `[0.6, -0.7, 0, 0] rad` 并自锁的假设。机身 IMU 只读用于双臂重力补偿。

SDK 的 DDS 帧仍为固定整机结构；未配置的腰部、底盘、手部等电机字段全零（含 mode、位置、速度、力矩、kp、kd）。**SDK 整机固件 Hold 的启动、停止和退出保护保留**，这与仅注册双臂控制器是两个不同层面的范围。控制环境与此前真机脚本相同：PC 控制已就绪，其他 LowCmd 发布者已停止；本入口不自动切换整机控制权。

在当前开发机运行（换到机器人电脑时使用该电脑的 SDK Python 和项目路径）：

```bash
# 完整离线检查及虚拟回放，不连接机器人
/home/tang/Project/Stark/stark_sdk_py/.venv/bin/python \
  /home/tang/Project/Hand_Eye_Calibration/real/Head_calibration/head_camera_sim_to_real.py \
  --dry-run

# 真机执行：双臂先回零，左臂保持，右臂标定；eth0 换成实际 DDS 网卡
/home/tang/Project/Stark/stark_sdk_py/.venv/bin/python \
  /home/tang/Project/Hand_Eye_Calibration/real/Head_calibration/head_camera_sim_to_real.py \
  eth0 --execute
```

默认 `--speed 0.5`，只缩放运动速度，**2 秒停留不随速度缩放**。当前轨迹标称约 **17 分 28 秒**，另加启动保持、实测起点回零和实际稳定等待。默认半速的关节速度不超过 0.15 rad/s，加速度不超过 0.125 rad/s²。`--plan`、`--robot-config`、`--sdk-root`、`--eno-root` 和 `--output` 可显式指定；输出目录必须尚不存在。不要使用旧入口的 `--arm right` 来执行这套头部相机轨迹。

每次启动重建当前 SDK 的掌侧小板场景，核对模型、装配、相机及源文件指纹，重新检查全部 3,800 个路径采样。跨机器比较装配时，配置与指纹仍须完全一致，仅计算所得位姿允许 1e-12 的绝对浮点误差。实测双臂起点到零位的路径在固件 Hold 期间单独预检，场景包含两只灵巧手和掌侧板/支架，按最大 0.01 rad 的关节步长检查两臂和环境碰撞、关节范围及右 J6 +22° 上限，通过后才释放并执行。此为离散几何检查，不是连续碰撞或动力学证明。启动保持和归零沿用已用的老化测试流程；双臂回零到位后连续静止 1 秒才进入采集轨迹；任一臂未到位超时都停止，不产生采集事件。每个拍照点要求双臂位置误差 ≤0.03 rad、由相邻位置计算的速度 ≤0.03 rad/s，并连续满足 2 秒；中间移动会重新计满 2 秒，额外等待超过 5 秒仍未完成则停止。反馈新鲜度、驱动状态、温度、力矩、0.10 rad 跟随误差与 SDK 过载保护继续逐周期检查。

相机在独立进程中持续读帧，保存原生像素，不在应用层裁切、缩放或去畸变。控制侧持续缓存双臂反馈；在每个 2 秒稳定窗口结束时，从相机缓冲中选择稳定满 1 秒后的第一张图，每相机选帧延迟最多 100 ms，两张图曝光间隔最多 20 ms。该方式不是硬件同步触发，左右曝光时间分别记录。相机未就绪时不启动双臂控制；运行中断流、图像保存失败、反馈无法配对等情况会终止并标记未完成。

`samples.jsonl` 与 `points/<id>_<use>.json` 保存每张图的路径、SHA256、原始曝光时间戳、时钟映射、14 维双臂实测关节位置/速度/力矩、曝光前后反馈及插值权重、`T_body_face_r_wrist`。此变换将腕部坐标映射到躯干 `body_face`；**不需要腰部角度，也不记录腰部电机数据**。头部采集明确关闭 SDK 遥测及整机 DDS 原始包记录，避免其中夹带腰部字段。腕部标定原有日志行为不变。静态 URDF、仿真轨迹及碰撞场景快照仍保留用于追溯，它们不是实测腰部数据。

相机时间是 SDK 提供的 `CLOCK_REALTIME` 曝光中点，再映射到主机 `CLOCK_MONOTONIC`。反馈时间是 SDK 发布时刻，**不是编码器硬件采样时刻**；配对时保留前后原始反馈，间隔超过 50 ms 则拒绝。`stable_window_monotonic_ns_estimate` 是控制侧估算的稳定区间，不是曝光时间。`dataset_manifest.json` 保存这些时间语义、11×8 内角点、6 mm 格宽、以米为单位的角点坐标、相机模式、URDF 和采集代码快照。真实 K、畸变及腕部到板的安装变换待标定，不把仿真假设写成真值。计算手眼外参时需统一对称棋盘的角点方向。

机器人和相机关闭后，用实际保存的图片检测角点，在 `coverage/` 生成：

- `head_forward_left.png`、`head_forward_right.png`、`coverage_both.png`：原生画幅上的累计角点凸包覆盖；灰色未覆盖，红/橙/黄为 1/2/3 次，绿色为至少 4 次。
- `*_counts.npy`：每像素的覆盖次数；`detections.jsonl`：每图检测结果、角点和像素间距。
- `coverage_report.json`：左右实际检测数、覆盖率和双画面按像素加权的覆盖率。

覆盖率仅累计 105 个拟合点，12 个验证点单独记录。这里统计的是**内角点凸包覆盖率**，不等同于包括白边的整块板面覆盖率，也不使用仿真预测代替实拍检测。采集完成不代表每张图都能检测成功，检测失败会明确计入报告。

日志默认在 `output/real/Head_calibration/head_right_<mode>_<time>/`，包括真实执行配置快照、`source_simulation_trajectory.json`、转换后的 `trajectory.json`、`capture_events.jsonl` 和 `run_report.json`；真机另保存启动归零预检、重建场景、上述图像及标定数据。转换结果保留 `hardware_validated: false`，安装位置、光心和成像参数仍是仿真假设。

全程离线回放输出 117 条稳定窗口，腕部 FK 与仿真一致。测试覆盖双臂非零起点回零、左臂未到位阻止标定、回零后左臂漂移停止、途中碰撞和 J6 超限拒绝、归零预检失败时不释放 Hold、2 秒连续稳定计时，以及 SDK 原生帧中腰部等其他电机字段全零。用户已完成这版 117 点真机运动；此前运行仅记录运动窗口，没有对应图片，需要使用当前采集入口重新执行才能获得成套标定图像。


转换结果格式升级为 `sw1_head_camera_dual_home_right_arm_real_v2`。`joint_names`、`desired_arm_q_rad` 为左 7 + 右 7 共 14 维，`controlled_groups` 为双臂；`calibration_motion_groups` 为右臂，`calibration_hold_groups` 为左臂。原仿真轨迹仍是右臂 7 维，采集点、右臂目标、停留时间和 J6 上限均不变。

在机器人电脑 `eno@10.46.106.122` 上运行：

```bash
docker exec -it stark-sdk-py-dev-1 \
  python /root/application_ws/Hand_Eye_Calibration/real/Head_calibration/head_camera_sim_to_real.py \
  eth0 --execute --speed 1.0
```

相机检查（只打开相机，不控制机器人；输出目录必须尚不存在）：

```bash
docker exec -it -w /root/application_ws/Hand_Eye_Calibration stark-sdk-py-dev-1 \
  python -m real.Head_calibration.camera_capture
```

需要重新生成已采集数据的覆盖率时，替换下方路径为该次采集目录：

```bash
docker exec -it -w /root/application_ws/Hand_Eye_Calibration stark-sdk-py-dev-1 \
  python -m real.Head_calibration.coverage_report \
  /root/application_ws/Hand_Eye_Calibration/output/real/Head_calibration/该次采集目录
```

公共控制实现位于 [real/common](../common/README.md)。本目录仅维护头部标定入口、双臂配置、轨迹与启动路径校验。

```bash
python -m pytest -q real/Head_calibration real/common
```

历史运行记录随目录迁移，内部记录的原路径与源文件哈希原样保留，供追溯使用。

真机启动读取工程根目录 `plans/` 中的固定轨迹和场景，不依赖 `output/`。在没有采集或处理任务运行时，可以清空 `output/` 后重新录制；`plans/`、执行代码及配置应保留。
