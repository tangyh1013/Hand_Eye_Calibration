# SW1 V2 标定 sim-to-real

## 当前方案：右手持板，头部相机观察

入口为 **`head_camera_sim_to_real.py`**，读取 `../../sim/Wrist_calibration/artifacts/head_right_motion_j6_limited/trajectory.json`，对应 Q12-100-6 掌侧支架及 1632×1264 头部双目仿真。全部 **158 个拍照点（149 拟合 + 9 验证）连续稳定停留至少 2 秒**，移动中不产生采集事件。保留合格点的顺序，重新检查连接路径并使用五次插值，正常结束时右臂回到 pose2 零位。

2026-11-26 的原轨迹运行在第 058 点出现 J6 到位超时：目标 +30.12°，实测停在约 +25.37°，最后 5 秒估算力矩为 15.5–16.2 Nm。现场物理原因尚未确认。根据这次记录，**J6 正向临时规划上限设为 +22°**，留出余量；这不是对真实机械限位的测量。新轨迹删除 14 个超出规划范围的拍照点，最大 J6 目标为 +21.57°，累计板面覆盖率为左 86.81%、右 86.39%。真机入口对全部运动目标及启动回零路径执行此上限，拒绝原始宽范围轨迹；力矩限制和到位容差不变。

如果机器人仍在本次故障的顶住姿态，先按现场既有操作方式检查腕部/支架/线缆并退回无干涉的 pose2，再启动新轨迹。脚本不会从超出临时规划范围的实测起点自动运动。原运行的 50 条成功停点事件和遥测仍保留；它们不等同于已确认采集了 50 张相机图片。

只注册 `right_arm`，控制右臂 7 个关节。`head_camera_robot_config.json` 指向仅含右臂槽位的 `right_arm_only_busi.yaml`（SHM 槽 3，对应电机 19–25）。左臂只读检查，须已处于 pose2 零位，偏离超过 0.03 rad 即停止；不会给左臂发送保持或运动目标。腰部沿用 `[0.6, -0.7, 0, 0] rad` 的 pose2 机械自锁假设，不读取腰部电机，也不下发腰部控制指令。机身 IMU 仍只读用于右臂重力补偿。

SDK 的 DDS 帧仍为固定整机结构；未配置的左臂、腰部等电机字段全零。**SDK 整机固件 Hold 的启动、停止和退出保护保留**，这与仅注册右臂控制器是两个不同层面的范围。控制环境与此前真机脚本相同：PC 控制已就绪，其他 LowCmd 发布者已停止；本入口不自动切换整机控制权。

在当前开发机运行（换到机器人电脑时使用该电脑的 SDK Python 和项目路径）：

```bash
# 完整离线检查及虚拟回放，不连接机器人
/home/tang/Project/Stark/stark_sdk_py/.venv/bin/python \
  /home/tang/Project/Hand_Eye_Calibration/real/Wrist_calibration/head_camera_sim_to_real.py \
  --dry-run

# 真机执行，仅右臂；eth0 换成实际 DDS 网卡
/home/tang/Project/Stark/stark_sdk_py/.venv/bin/python \
  /home/tang/Project/Hand_Eye_Calibration/real/Wrist_calibration/head_camera_sim_to_real.py \
  eth0 --execute
```

默认 `--speed 0.5`，只缩放运动速度，**2 秒停留不随速度缩放**。当前轨迹标称约 **20 分 29 秒**，另加启动保持、实测起点回零和实际稳定等待。默认半速的关节速度不超过 0.15 rad/s，加速度不超过 0.125 rad/s²。`--plan`、`--robot-config`、`--sdk-root`、`--eno-root` 和 `--output` 可显式指定；输出目录必须尚不存在。不要使用旧入口的 `--arm right` 来执行这套头部相机轨迹。

每次启动重建当前 SDK 的掌侧小板场景，核对模型、装配、相机及源文件指纹，重新检查全部 4,127 个路径采样。跨机器比较装配时，配置与指纹仍须完全一致，仅计算所得位姿允许 1e-12 的绝对浮点误差。实测右臂起点到零位的路径在固件 Hold 期间单独预检，通过后才释放并执行。启动保持和归零沿用已用的老化测试流程；回零到位后连续静止 1 秒才进入采集轨迹。每个拍照点要求右臂位置误差 ≤0.03 rad、由相邻位置计算的速度 ≤0.03 rad/s，并连续满足 2 秒；中间移动会重新计满 2 秒，额外等待超过 5 秒仍未完成则停止。反馈新鲜度、驱动状态、温度、力矩、0.10 rad 跟随误差与 SDK 过载保护继续逐周期检查。

此入口负责运动及稳定窗口记录，**相机录像由外部采集器完成**。每点结束后 `capture_events.jsonl` 写出 ID、用途、右臂实测状态、只读左臂位置、稳定持续时间及 `T_base_gripper_assuming_locked_waist`（此处 gripper 为 `r_wrist`）。`stable_window_monotonic_ns_estimate` 是根据稳定持续时间和事件时刻估算的主机单调时钟区间，供连续录像选帧；它不是相机曝光时间，也不是在点位继续等待的拍照触发信号。实际图像应按曝光时间关联该窗口内的反馈。

日志默认在 `artifacts/head_right_<mode>_<time>/`，包括真实执行配置快照、`source_simulation_trajectory.json`、转换后的 `trajectory.json`、`capture_events.jsonl` 和 `run_report.json`；真机另保存启动归零预检、重建场景和 DDS 遥测。转换结果保留 `hardware_validated: false`，安装位置、光心和成像参数仍是仿真假设。

全程离线回放已输出 158 条稳定窗口，实测反馈模拟的腕部 FK 与仿真一致。测试覆盖右臂单控制器生命周期、左臂漂移停止、归零预检失败时不释放 Hold、2 秒连续稳定计时，以及 SDK 原生帧中其他电机字段全零。**这次加入 J6 规划上限的修正轨迹尚未在真机执行。**

## 旧方案：腕部相机观察远处固定板

真机入口为 `sim_to_real.py`，从 `../../sim/Wrist_calibration/artifacts/calibration_motion/trajectory.json` 读取已规划的轨迹。本目录负责关节运动和停点记录，仿真与渲染仍在 `sim/Wrist_calibration/`。

控制流程参考 `stark_eno_test/durability/real_arm/sw1_arm_load_test.py` 和 `sw1_arm_pose_switch_enoa1.py`，复用 `durability/common` 中的双臂驱动启动检查、时序预算和遥测收尾。当前实现已通过离线和模拟硬件测试，尚未在真机上执行。

**只注册左右臂控制器，只对双臂 14 个关节下发运动目标。** 不读取或检查腰部编码器、速度或漂移。腰部沿用用户确认的 pose2 机械自锁假设；独立只读订阅仅获取机身 IMU，用于双臂重力补偿。没有腰部或上身组合控制器，不发送腰部位置保持、增益或力矩目标，也不自动接管 local_controller。

`arms_only_busi.yaml` 只配置双臂槽位。SDK 的 `rt/lowcmd` 仍是固定 35 槽整机帧，未配置的腰部、底盘等槽位全部为零（包括 mode、q、dq、tau、kp、kd）；并非独立的双臂 DDS 协议。**SDK 的整机固件 Hold 启停保护仍保留，不能声称启停 API 只影响双臂。** 此实现以用户确认的腰部机械自锁为前提。

当前只接受 `board_facing_v3_cumulative` 轨迹。离线转换按关节角和 URDF 重算运动段相机朝向，检查板中心偏角 ≤60°、仰角 −30° 至 +35°、滚转 ±70°、相机至板中心距离 0.50–0.95 m，不会信任文件中声称的相机位姿。允许横向扫视和滚转，是为了使远板覆盖画面四周；旧轨迹朝下约 62° 的姿态仍会被拒绝。几何约束共享自 `sim/Wrist_calibration/camera_geometry.py`。这些是名义安装与 pose2 下的离线检查，不代表真机光轴已经实测。

## 文件

| 文件 | 用途 |
| --- | --- |
| `sim_to_real.py` | 离线验证、真机启动、200 Hz 下发与日志 |
| `sim_to_real_plan.py` | 关节映射、模型/限值检查、五次插值与正运动学 |
| `sim_to_real_runtime.py` | 反馈检查、到位判定与连续静止计时 |
| `robot_config.json` | 仅左右臂控制器、模型、增益和力矩限值 |
| `arms_only_busi.yaml` | 仅配置双臂槽位的 SDK bridge 配置，保留固件 Hold 保护 |
| `body_imu_observer.py` | 只订阅 LowState 的机身 IMU，不读取腰部电机，不创建 DDS writer |
| `test_*.py` | 流程、只读反馈与原生 bridge 帧的离线测试 |
| `artifacts/<run>/` | 本次转换的轨迹、配置快照、停点事件与运行报告 |

## 运行

使用 SDK 的 Python 3.11 环境。以下命令从项目根目录运行。

```bash
cd ~/application_ws/Hand_Eye_Calibration
source ../stark_sdk_py/.venv/bin/activate

# 默认是离线模式，不创建 Robot、不连接 DDS，也不按真实时长等待
python \
  real/Wrist_calibration/sim_to_real.py --dry-run

# 只验证左臂 54 个停点
python \
  real/Wrist_calibration/sim_to_real.py --dry-run --arm left

# 真机执行。腰部已在 pose2 且机械自锁，PC 控制已就绪
# direct 模式要求 local_controller 和其他 LowCmd 发布者已停止
python \
  real/Wrist_calibration/sim_to_real.py eth0 --execute --arm both --speed 0.5
```

`--arm` 可选 `left`、`right`、`both`。默认先左臂 54 点并归位，再右臂 54 点并归位。两侧各 48 个拟合停点、6 个独立验证停点；不宜直接连接的停点经 pose2 过渡，当前合计 115 段。`--speed` 范围为 `(0, 1]`，默认 0.5，仅延长运动段，保持每个拍摄点至少连续稳定 1 秒。默认标定轨迹约 17 分 43 秒，另加启动检查、按当前位置计算的回零时间及实际到位等待。

持续下发和生命周期参照 `stark_eno_test/durability/real_arm/sw1_arm_load_test.py --enoa1`：在固件 Hold 内完成准备，释放后立即进入同一 SDK 控制循环；手眼采集另外保留实测到位和静止判据，不采用老化测试配置中放大的力矩限值或更高的速度档。

只支持 `--control-mode direct`（默认），已移除自动整机控制权切换的 `handoff` 模式。执行前控制环境须已准备好；脚本不调用 local_controller 的接管或归还接口，不会替用户终止其他控制进程。SDK 自身的固件 Hold 生命周期仍照常执行。

默认从当前 Python 环境中安装的 `stark_sdk_py` 定位 SDK，`stark_eno_test` 默认位于 SDK 的同级目录。仿真轨迹中记录的开发机绝对 URDF 路径会按 SDK 内的 `src/stark_sdk_py/descriptor/` 相对位置映射到当前 SDK；仍严格核对原始 URDF 和 pose2 配置的 SHA256，不修改源轨迹或跳过一致性校验。

`--plan`、`--robot-config`、`--sdk-root`、`--eno-root` 可以指定路径。`--output` 必须指向尚不存在的目录，防止覆盖已有记录。调用不带 `--execute` 时始终保持离线模式。

## 动作与检查

当前固定板中心为 base_link 中 `[1.25, 0.00, 0.95] m`，板竖直，长边水平；拍摄时相机至板中心约 0.50–0.90 m。旧近板方案和 1.80 m 板位均与当前布置不相同。导出的 `required_fixed_board` 保存完整板位，启动输出也打印板中心。当前执行版本为 `arms_only_assumed_locked_waist_v5_measured_start_homing`，导出格式为 `sw1_wrist_sim_to_real_v2`，不使用腰部反馈。`artifacts/arms_only_cumulative_85/` 是旧版本的离线结果。旧 `cumulative_85/` 含腰部控制配置，已被此版本替代，不再作为执行输入；旧的 `near_board_1m/` 也已失效。


启动时仅检查双臂：读取实测关节角，以该位置作为接管参考，先由 SDK 进入固件 Hold。当前姿态可以不在零位。程序生成从实测姿态到双臂零位的五次平滑回零轨迹，按最大关节行程自动确定时间；速度不超过 `0.35 * speed` rad/s，加速度不超过 `0.6 * speed²` rad/s²，最短 2 秒。回零路径在 Hold 期间通过 `stark_calibration` 的预检，检查关节范围、自碰撞、双臂碰撞、地面及标定板间隙，沿用原仿真场景的装配重叠容差，不把当前位置的碰撞当作允许基线。预检结果、实测起点、目标、时长和模型指纹保存在 `startup_homing.json`，场景保存在 `startup_homing_scene.xml`；预检失败则退出，不释放 Hold 开始回零。路径预检仅针对模型中的环境，现场布置仍须与模型一致。

预检通过后，SDK 释放 Hold 并立即进入 200 Hz 双臂循环，先连续刷新实测起点的保持指令，逐周期检查驱动状态、反馈、力矩、限位与跟随误差。驱动健康检查满 2 秒且双臂速度不超过 0.03 rad/s 后开始已预检的回零；启动保持最多额外等待 5 秒，超时退出。零位误差不超过 0.03 rad 且连续静止 1 秒后才进入标定轨迹，原来的“接近零位”条件移至回零完成阶段。轨迹几何计算仍假定腰部机械锁定在 `[0.6, -0.7, 0, 0] rad`；脚本不读取也不调整腰部，不注册腰部、底盘和灵巧手控制器。

SW1 V2 双臂拆分模型与仿真整机模型的关节名称、轴、原点和限位逐项核对，按名字映射 14 个角度，不进行左右符号翻转。五次插值同时提供位置、速度和加速度。原轨迹速度上限为 0.35 rad/s，加速度上限为 0.60 rad/s²，默认 0.5 倍速后的峰值分别不超过 0.175 rad/s 和 0.15 rad/s²。

配置中的 PD 增益取自老化测试。双臂按用户指定的 V2 电机保护参数配置，与正常 SDK 示例一致：J1～J7 的峰值限制为 `[67, 67, 67, 24, 19, 19, 19] Nm`，额定限制为 `[48, 48, 48, 9.5, 7.7, 7.7, 7.7] Nm`。计划校验仍拒绝超过这两组 SDK 边界的配置，也拒绝非正、非有限、维度错误和额定值超过峰值的参数；不再将 URDF 的 `effort` 作为电机峰值参数的额外上限。URDF 文件、角度限制、模型一致性和指纹校验保留。脚本逐周期的反馈力矩超峰值停止检查，以及 SDK 原有力矩和过载保护均保留。该参数更新不代表已确认现场腕部约 25° 处的停滞原因，也不构成真机动力学验证。机身 IMU 按整机 URDF 的固定安装旋转转换重力方向，在启动双臂控制器之前绑定到两臂的 SDK 重力源；不再通过腰部或上身组合控制器进行绑定。

每周期检查双臂反馈是否有限且新鲜、驱动是否 Operation Enabled、温度、实测力矩、关节限位和跟随误差。不访问腰部电机反馈，腰部未接入不会阻止执行。反馈及机身 IMU 过期阈值为 0.5 秒，双臂跟随误差上限为 0.10 rad，双臂温度阈值为 75°C。沿用老化测试 50 ms 的唤醒延迟和回调执行预算，超限即退出控制流程。

到达标定轨迹的停点后，双臂各关节位置误差须不超过 20°（0.34906585 rad），相邻实测关节位置差除以实际控制时间间隔得到的速度须不超过 0.03 rad/s，并连续满足 1 秒。原始 LowState dq 仍原样记录并检查有限值，但不再把它的瞬时尖峰用作静止计时复位依据；记录现场静止时出现了 dq 尖峰与位置几乎不变的不一致。中途不稳定会重新计时，额外等待超过 5 秒仍不满足则中止。20° 是采集停点到位判据的配置容差；运行中的 0.10 rad（约 5.73°）跟随误差保护仍逐周期生效，所以实际运行不能容许达到 20° 的跟随误差。回零完成时的 0.03 rad 门槛、关节限位、力矩和固件 Hold 保护保持不变。每次导出的 `trajectory.json` 用 `settled_position_tolerance_rad` 记录该容差；标定用的正运动学继续依据实测关节角计算。Ctrl+C、驱动异常、跟随超限等情况会结束回放，调用 SDK 的固件 Hold 和关闭流程，失败会报错，异常时不自动走返回路径。

启动顺序固定为：实测位置接管并 Hold → 预检回零路径 → 连续保持与驱动检查 → 双臂平滑回零 → 实测到位并连续静止 1 秒 → 标定轨迹。到达初始位置时打印 `[startup] initial arm position reached and settled; starting calibration`，并写出 `initial_position_ready.json`；它不计入 108 个标定停点。启动时不再将未回零的实测位置与全零作跟随误差比较；回零过程仍逐周期执行原有 0.10 rad 跟随误差和其他保护。

## 停点记录与图片采集

每个稳定停点输出一行 `capture_events.jsonl`，包含左右相机对应的停点 ID、拟合/验证用途、期望关节角、14 个实测手臂关节角及速度/力矩、反馈序号、来源时间戳、用于静止判定的 `settled_position_velocity_rad_s` 和 `T_base_gripper_assuming_locked_waist`。后者使用实测手臂角度及假定腰部 pose2 进行 URDF 正运动学计算，含义为将 `arm_link7_l` 或 `arm_link7_r` 坐标变换到 `base_link`。每条事件用 `assumed_fixed_waist_pose2_rad` 显式记录假定腰部角度，`observed` 仅包含双臂，不把假定腰部位置标为实测。文件写入和正运动学计算在独立线程执行。

**停点事件不是相机曝光事件，本脚本尚未读取或保存真实相机图片。** 后续采集器需要在这些稳定停点关联真实图像和机器人反馈，不能把事件的主机时间戳直接当作图像曝光时间。离线记录明确标为 `synthetic_feedback: true`，不能作为真实标定数据。

每次运行还保存 `initial_position_ready.json`（初始位置完成后）、`trajectory.json`、`source_robot_config.json`、`robot_config.json`、`arms_only_busi.yaml` 和 `run_report.json`。运行配置中的 bridge 路径指向本次目录的快照，执行前核验配置及 bridge 的哈希。导出文件明确记录 `controlled_groups` 为左右臂、`read_only_groups` 为空、`read_only_inputs` 为机身 IMU、`waist_feedback_used: false`、假定腰部角度以及保留的整机 Hold 范围。真实模式另启用老化测试相同的遥测，记录 `rt/lowcmd` 与 `rt/lowstate`。原仿真文件的 `simulation_only` 标记保留，转换结果标记 `hardware_validated: false`，运行报告区分完成、停止和失败。

当前轨迹仍来自名义 FOV、估计相机安装位置和固定板位，真实输出内参、光学安装、手部姿态与现场间隙还需实测核对。仿真复核 11,257 个路径姿态，包含手部的板平面保守间隙最小约 0.250 m，无新增穿透；仍包含原模型的装配重叠容差，不代表真机动力学已验证。左右各 48 张拟合图片的板面像素累计并集分别为 **85.80% / 85.66%**，含白边；单张面积约 7%–25%，内角点凸包累计覆盖约 70%–72%，这些指标分别统计。108 张仿真图均检出 88 个角点。真实采集后需要重算覆盖与标定结果。

## 离线测试

```bash
python -m pytest -q real/Wrist_calibration
```

测试使用内存中的假控制器验证正常结束、驱动故障、起始姿态错误、只读反馈故障和中断后的关闭顺序，不会实例化真实 Robot 或建立 DDS 连接。只读订阅测试验证完全没有腰部反馈时仍可获取机身 IMU、IMU 单位及安装旋转，并覆盖 IMU 失效和过期。启动保持测试覆盖持续刷新、短时速度尖峰后继续等待、持续不稳定时超时退出、驱动故障与中断停止。故障清理测试验证直接经 SDK close 收尾，保留原始错误，不向已故障的 SHM 通道再次请求 Hold。双臂守卫和到位判定只使用 14 个臂关节；记录测试核对所有 108 个停点的变换及腰部假设标记。原生帧测试用 g++ 编译 SDK 的真实 `bridge_domain.h`，检查启动、运动、停止三阶段未配置的腰部等槽位始终全零；不启动 bridge 进程。

回零回归测试覆盖非零起点的平滑接管、速度与加速度上限、预检拒绝时不启动运动、未回到零位时不进入标定，以及已记录中断姿态的真实模型路径预检。所有自动化测试均为离线或假控制器，不启动真机。
