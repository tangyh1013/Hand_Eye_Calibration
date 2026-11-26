# SW1 V2 头部相机标定 sim-to-real

## 当前方案：双臂启动回 pose2，随后右手持板标定

入口为 **`head_camera_sim_to_real.py`**，读取 `../../sim/Head_calibration/artifacts/head_right_motion_j6_22_replanned_20261126/trajectory.json`，对应 Q12-100-6 掌侧支架及 1632×1264 头部双目仿真。全部 **117 个拍照点（105 拟合 + 12 验证）连续稳定停留至少 2 秒**，移动中不产生采集事件。在 J6 上限内重新搜索、选点、排序并检查连接路径，使用五次插值，正常结束时右臂回到 pose2 零位。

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

此入口负责运动及稳定窗口记录，**相机录像由外部采集器完成**。每点结束后 `capture_events.jsonl` 写出 ID、用途、双臂实测状态、稳定持续时间及 `T_base_gripper_assuming_locked_waist`（此处 gripper 为 `r_wrist`）。`stable_window_monotonic_ns_estimate` 是根据稳定持续时间和事件时刻估算的主机单调时钟区间，供连续录像选帧；它不是相机曝光时间，也不是在点位继续等待的拍照触发信号。实际图像应按曝光时间关联该窗口内的反馈。

日志默认在 `artifacts/head_right_<mode>_<time>/`，包括真实执行配置快照、`source_simulation_trajectory.json`、转换后的 `trajectory.json`、`capture_events.jsonl` 和 `run_report.json`；真机另保存启动归零预检、重建场景和 DDS 遥测。转换结果保留 `hardware_validated: false`，安装位置、光心和成像参数仍是仿真假设。

全程离线回放已输出 117 条稳定窗口，实测反馈模拟的腕部 FK 与仿真一致。测试覆盖双臂非零起点回零、左臂未到位阻止标定、回零后左臂漂移停止、途中碰撞和 J6 超限拒绝、归零预检失败时不释放 Hold、2 秒连续稳定计时，以及 SDK 原生帧中腰部等其他电机字段全零。**这版双臂启动流程尚未在真机执行。**


转换结果格式升级为 `sw1_head_camera_dual_home_right_arm_real_v2`。`joint_names`、`desired_arm_q_rad` 为左 7 + 右 7 共 14 维，`controlled_groups` 为双臂；`calibration_motion_groups` 为右臂，`calibration_hold_groups` 为左臂。原仿真轨迹仍是右臂 7 维，采集点、右臂目标、停留时间和 J6 上限均不变。

在机器人电脑 `eno@10.46.106.122` 上运行：

```bash
/home/eno/application_ws/stark_sdk_py/.venv/bin/python \
  /home/eno/application_ws/Hand_Eye_Calibration/real/Head_calibration/head_camera_sim_to_real.py \
  eth0 --execute --speed 0.5
```

公共控制实现位于 [real/common](../common/README.md)。本目录仅维护头部标定入口、双臂配置、轨迹与启动路径校验。

```bash
python -m pytest -q real/Head_calibration real/common
```

历史运行记录随目录迁移，内部记录的原路径与源文件哈希原样保留，供追溯使用。
