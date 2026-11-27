# SW1 V2 腕部相机标定 sim-to-real

运行产物统一保存在工程根目录的 `output/real/Wrist_calibration/`，不写入 `real/Wrist_calibration/`。以下输出路径均相对工程根目录；终端会打印实际绝对路径。

头部相机的右臂持板任务见 [Head_calibration](../Head_calibration/README.md)。两套任务共用 [real/common](../common/README.md) 的执行流程与保护逻辑。

## 当前：外参数据采集入口

使用 **`wrist_extrinsic_capture.py`**。默认读取 `plans/Wrist_calibration/wrist_extrinsic_20261126/trajectory.json`，只保存图像和实测数据，之后另行用正式内参离线求外参。默认 dry-run 不连接相机或机器人。

腕部相机需要装回固定腕部安装位，观察场景中的 **Q12-800-60、800×600 mm 固定大板**，板中心 `base_link=[1.25, 0, 0.95] m`。手持 Q12-100-6 小板属于头部标定任务。当前仿真沿用相机无遮挡假设，固定板及躯干在采集过程中必须保持不动。

- 启动时双臂先回 pose2；默认先左臂后右臂，每侧 40 拟合点 + 8 验证点；非活动臂保持零位。`--arm left/right` 只执行所选侧的 48 个拍照点，启动仍双臂回零。
- 不注册腰部控制器，不读取/记录腰部电机；仅双臂命令和只读机身 IMU。SDK 原有整机固件 Hold 启停范围仍保留，见下文协议说明。
- 每个停点要求误差 ≤0.03 rad、位置差分速度 ≤0.03 rad/s，连续稳定 **2 秒**，在满 **1 秒后**选一张活动腕部图。右臂 J6 正向最大 **22°**，其他关节保留 0.04 rad 余量；超限起点会在回零前被拒绝。
- 图像 **1632×1264**，`--camera-fps 10` 为待实机确认的默认请求值，可改为 2–30 Hz。启动先核验分辨率、到帧率和两路帧流，失败时不开始双臂控制；不把低分辨率图放大充数。
- `--speed 1.0` 名义约 9 分 41 秒，默认 0.5 约 16 分 8 秒，另加启动和稳定等待；2 秒停留不随 speed 缩放。

在本地 SDK 环境运行：

```bash
cd /home/tang/Project/Hand_Eye_Calibration

# 完整离线验证与虚拟回放，不连接设备
/home/tang/Project/Stark/stark_sdk_py/.venv/bin/python \
  -m real.Wrist_calibration.wrist_extrinsic_capture --dry-run --arm both --speed 0.5

# 在实际连接机器人的计算机上执行；先确认固定板和腕部安装与仿真一致
# 路径与 Python 应使用该计算机的本地项目/SDK 环境
/home/tang/Project/Stark/stark_sdk_py/.venv/bin/python \
  -m real.Wrist_calibration.wrist_extrinsic_capture eth0 \
  --execute --arm both --speed 0.5 --camera-fps 10

# 只读相机检查，既不注册控制器也不运动
/home/tang/Project/Stark/stark_sdk_py/.venv/bin/python \
  -m real.Wrist_calibration.camera_capture --camera-fps 10
```

WebRTC 通过 SDK `CameraSet`/`MediaSessionRunner` 请求 `wrist_left`、`wrist_right`，使用 SDK 自身的媒体服务配置。此处相机读帧与转换在独立进程中，图像写盘和反馈配对在后台线程中，不在 200 Hz 控制回调中执行。

**时间戳说明：** 目前没有验证腕部 WebRTC 发送端时钟与曝光语义。默认按主机接收时间选帧、插值机器人反馈，明确标记 `pose_pairing_basis=receiver_arrival_proxy`、`exposure_time_verified=false`，不把接收时间叫作曝光时间。同步保存 SDK 原始发送时间戳、接收单调/实时时间、2 秒稳定窗口及前 1 秒附近的双臂原始反馈，供离线对齐检查。若媒体链路存在超过 1 秒的延迟，默认选帧可能仍来自未稳定阶段，正式求解前需检查或确认时钟/延迟；不能仅依据图像已到达而保证曝光稳定。

只有独立确认发送时间戳与主机 realtime 映射后，才设置 `--source-clock realtime --source-to-host-offset-ms VALUE`。VALUE 定义为主机 realtime 减发送时钟；这仍不自动证明时间戳代表物理曝光。已知映射下还会拒绝超前 5 ms 或陈旧超过 1 秒的帧。内参必须匹配此输出流、分辨率及其出厂矫正方式。

每次新建 `output/real/Wrist_calibration/wrist_extrinsic_real_<UTC>/`（由 `[output]` 打印，可用 `--output` 指定）：

| 文件 | 内容 |
| --- | --- |
| `images/wrist_left/*.png`、`images/wrist_right/*.png` | 每个停点一张活动腕部原生图；PNG 不会消除 WebRTC 原有压缩 |
| `samples.jsonl`、`points/<ID>_<use>.json` | 图片路径/哈希、fit/validation、发送/接收时间、配对实测双臂 q/dq/torque、反馈插值括号、`T_body_face_gripper`、停点周围原始反馈 |
| `dataset_manifest.json` | 棋盘格米制点、相机模式、时间戳语义、坐标定义、完成数量；K/D 与外参均为空待填 |
| `robot_model.urdf`、`capture_code/` | 模型和采集代码快照及 SHA256 |
| `trajectory.json`、`source_simulation_trajectory.json`、`capture_events.jsonl` | 执行计划、仿真计划和实测稳定事件 |
| `startup_homing.json`、`run_report.json` | 回零预检、运行和采集完成状态 |
| `coverage/coverage_both.png`、`coverage_report.json`、`detections.jsonl` | 停止运动后，从实拍重新检测角点得到的覆盖图、比例和逐图检测结果 |

`coverage_report.json` 与 `detections.jsonl` 均在 `coverage/` 中。覆盖统计只计拟合图的内角点凸包，排除验证图、移动帧和标定板白边；检测失败的图保留在数据中并标记，不静默删图。可重算：

```bash
python -m real.Wrist_calibration.coverage_report /absolute/path/to/dataset --workers 4
```

外参参考系为 **body_face**，末端为 **arm_link7_l/r**，光学相机为 x 右、y 下、z 前：
`T_body_face_gripper_i @ T_gripper_camera @ T_camera_board_i = T_body_face_board`。
固定未知量是每只腕部的 `T_gripper_camera` 和静止板的 `T_body_face_board`。躯干以上的相对 FK 消去上游腰部变换，因此此采集不需要腰部电机数据；如需相机相对底座的绝对外参，仍需另有已知的底座到躯干变换。

## 旧入口：仅运动和停点事件

以下内容对应保留的 `sim_to_real.py` 和旧 108 点方案。旧入口不读取相机；不会把新版外参轨迹误当作旧采集执行。上面的 `wrist_extrinsic_capture.py` 才会保存原生图像，且采用更严格的 0.03 rad / 2 秒稳定判据。

## 腕部相机观察远处固定板

真机入口为 `sim_to_real.py`，从 `plans/Wrist_calibration/calibration_motion/trajectory.json` 读取已规划的轨迹。本目录负责关节运动和停点记录，仿真与渲染仍在 `sim/Wrist_calibration/`。

控制流程参考 `stark_eno_test/durability/real_arm/sw1_arm_load_test.py` 和 `sw1_arm_pose_switch_enoa1.py`，复用 `durability/common` 中的双臂驱动启动检查、时序预算和遥测收尾。当前实现已通过离线和模拟硬件测试，尚未在真机上执行。

**只注册左右臂控制器，只对双臂 14 个关节下发运动目标。** 不读取或检查腰部编码器、速度或漂移。腰部沿用用户确认的 pose2 机械自锁假设；独立只读订阅仅获取机身 IMU，用于双臂重力补偿。没有腰部或上身组合控制器，不发送腰部位置保持、增益或力矩目标，也不自动接管 local_controller。

`arms_only_busi.yaml` 只配置双臂槽位。SDK 的 `rt/lowcmd` 仍是固定 35 槽整机帧，未配置的腰部、底盘等槽位全部为零（包括 mode、q、dq、tau、kp、kd）；并非独立的双臂 DDS 协议。**SDK 的整机固件 Hold 启停保护仍保留，不能声称启停 API 只影响双臂。** 此实现以用户确认的腰部机械自锁为前提。

当前只接受 `board_facing_v3_cumulative` 轨迹。离线转换按关节角和 URDF 重算运动段相机朝向，检查板中心偏角 ≤60°、仰角 −30° 至 +35°、滚转 ±70°、相机至板中心距离 0.50–0.95 m，不会信任文件中声称的相机位姿。允许横向扫视和滚转，是为了使远板覆盖画面四周；旧轨迹朝下约 62° 的姿态仍会被拒绝。几何约束共享自 `sim/Wrist_calibration/camera_geometry.py`。这些是名义安装与 pose2 下的离线检查，不代表真机光轴已经实测。

## 文件

| 文件 | 用途 |
| --- | --- |
| `sim_to_real.py` | 腕部任务命令行入口，调用公共执行流程 |
| `sim_to_real_plan.py` | 腕部轨迹转换、固定板与腕部相机几何校验 |
| `../common/runtime.py` | 反馈检查、到位判定与连续静止计时 |
| `robot_config.json` | 仅左右臂控制器、模型、增益和力矩限值 |
| `arms_only_busi.yaml` | 仅配置双臂槽位的 SDK bridge 配置，保留固件 Hold 保护 |
| `../common/body_imu_observer.py` | 只订阅 LowState 的机身 IMU，不读取腰部电机，不创建 DDS writer |
| `test_*.py` | 流程、只读反馈与原生 bridge 帧的离线测试 |
| `output/real/Wrist_calibration/<run>/` | 本次转换的轨迹、配置快照、停点事件与运行报告 |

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

当前固定板中心为 base_link 中 `[1.25, 0.00, 0.95] m`，板竖直，长边水平；拍摄时相机至板中心约 0.50–0.90 m。旧近板方案和 1.80 m 板位均与当前布置不相同。导出的 `required_fixed_board` 保存完整板位，启动输出也打印板中心。当前执行版本为 `arms_only_assumed_locked_waist_v5_measured_start_homing`，导出格式为 `sw1_wrist_sim_to_real_v2`，不使用腰部反馈。`output/real/Wrist_calibration/arms_only_cumulative_85/` 是旧版本的离线结果。旧 `cumulative_85/` 含腰部控制配置，已被此版本替代，不再作为执行输入；旧的 `near_board_1m/` 也已失效。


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
python -m pytest -q real/Wrist_calibration real/common
```

测试使用内存中的假控制器验证正常结束、驱动故障、起始姿态错误、只读反馈故障和中断后的关闭顺序，不会实例化真实 Robot 或建立 DDS 连接。只读订阅测试验证完全没有腰部反馈时仍可获取机身 IMU、IMU 单位及安装旋转，并覆盖 IMU 失效和过期。启动保持测试覆盖持续刷新、短时速度尖峰后继续等待、持续不稳定时超时退出、驱动故障与中断停止。故障清理测试验证直接经 SDK close 收尾，保留原始错误，不向已故障的 SHM 通道再次请求 Hold。双臂守卫和到位判定只使用 14 个臂关节；记录测试核对所有 108 个停点的变换及腰部假设标记。原生帧测试用 g++ 编译 SDK 的真实 `bridge_domain.h`，检查启动、运动、停止三阶段未配置的腰部等槽位始终全零；不启动 bridge 进程。

回零回归测试覆盖非零起点的平滑接管、速度与加速度上限、预检拒绝时不启动运动、未回到零位时不进入标定，以及已记录中断姿态的真实模型路径预检。所有自动化测试均为离线或假控制器，不启动真机。

真机启动读取工程根目录 `plans/` 中的固定轨迹和场景，不依赖 `output/`。在没有采集或处理任务运行时，可以清空 `output/` 后重新录制；`plans/`、执行代码及配置应保留。
