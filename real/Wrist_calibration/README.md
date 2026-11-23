# SW1 V2 腕部相机标定 sim-to-real

真机入口为 `sim_to_real.py`，从 `../../sim/Wrist_calibration/artifacts/calibration_motion/trajectory.json` 读取已规划的轨迹。本目录负责关节运动和停点记录，仿真与渲染仍在 `sim/Wrist_calibration/`。

控制流程参考 `/home/tang/eno/stark_eno_test/durability/real_arm/sw1_arm_load_test.py` 和 `sw1_arm_pose_switch_enoa1.py`，复用 `durability/common` 中的双臂驱动启动检查、时序预算和遥测收尾。当前实现已通过离线和模拟硬件测试，尚未在真机上执行。

**按双臂台架方式运行：只注册左右臂控制器，只读取和控制双臂 14 个关节。** 不创建腰部观察器，不绑定 IMU 重力源，不读取或检查腰部姿态、速度和漂移，不注册腰部或上身组合控制器。双臂使用与老化测试相同的 `advanced_arm`，保持 SDK 固定安装重力模型，未绑定任何外部重力回调。

参考 `/home/tang/eno/stark_eno_test/durability/real_arm/sw1_arm_load_test.py` 的默认 `--controller-set arms` 路径：它跳过 `waist/mobile_base`，且仅显式指定 `--waist` 才注册腰部保持。本脚本的配置直接只含左右臂，不提供腰部选项。SDK 源码未修改。

`arms_only_busi.yaml` 只配置双臂槽位，未配置的腰部、底盘等控制槽位全零。**隔离范围是本项目的控制和记录逻辑：原 SDK 仍接收固定整机 LowState 报文并做其内置 IMU 完整性校验，整机固件 Hold 启停保护也保留。** 此实现与台架代码一样使用 SDK，不修改、绕过其底层协议或保护，不声称底层报文只含双臂。

当前只接受 `board_facing_v3_cumulative` 轨迹。离线转换按关节角和 URDF 重算运动段相机朝向，检查板中心偏角 ≤60°、仰角 −30° 至 +35°、滚转 ±70°、相机至板中心距离 0.50–0.95 m，不会信任文件中声称的相机位姿。允许横向扫视和滚转，是为了使远板覆盖画面四周；旧轨迹朝下约 62° 的姿态仍会被拒绝。几何约束共享自 `sim/Wrist_calibration/camera_geometry.py`。这些是名义安装与 pose2 下的离线检查，不代表真机光轴已经实测。

## 文件

| 文件 | 用途 |
| --- | --- |
| `sim_to_real.py` | 离线验证、真机启动、200 Hz 下发与日志 |
| `sim_to_real_plan.py` | 关节映射、模型/限值检查、五次插值与正运动学 |
| `sim_to_real_runtime.py` | 反馈检查、到位判定与连续静止计时 |
| `robot_config.json` | 仅左右臂控制器、模型、增益和力矩限值 |
| `arms_only_busi.yaml` | 仅配置双臂槽位的 SDK bridge 配置，保留固件 Hold 保护 |
| `test_*.py` | 流程、只读反馈与原生 bridge 帧的离线测试 |
| `artifacts/<run>/` | 本次转换的轨迹、配置快照、停点事件与运行报告 |

## 运行

使用 SDK 的 Python 3.11 环境。以下命令从项目根目录运行。

```bash
cd /home/tang/Project/Hand_Eye_Calibration

# 默认是离线模式，不创建 Robot、不连接 DDS，也不按真实时长等待
/home/tang/Project/Stark/stark_sdk_py/.venv/bin/python \
  real/Wrist_calibration/sim_to_real.py --dry-run

# 只验证左臂 54 个停点
/home/tang/Project/Stark/stark_sdk_py/.venv/bin/python \
  real/Wrist_calibration/sim_to_real.py --dry-run --arm left

# 真机执行。腰部已在 pose2 且机械自锁，PC 控制已就绪
# direct 模式要求 local_controller 和其他 LowCmd 发布者已停止
/home/tang/Project/Stark/stark_sdk_py/.venv/bin/python \
  real/Wrist_calibration/sim_to_real.py eth0 --execute --arm both --speed 0.5
```

`--arm` 可选 `left`、`right`、`both`。默认先左臂 54 点并归位，再右臂 54 点并归位。两侧各 48 个拟合停点、6 个独立验证停点；不宜直接连接的停点经 pose2 过渡，当前合计 115 段。`--speed` 范围为 `(0, 1]`，默认 0.5，仅延长运动段，保持每个拍摄点至少连续稳定 1 秒。默认完整时间加初始对齐约 17 分 46 秒，另计实际到位等待。

只支持 `--control-mode direct`（默认），已移除自动整机控制权切换的 `handoff` 模式。执行前控制环境须已准备好；脚本不调用 local_controller 的接管或归还接口，不会替用户终止其他控制进程。SDK 自身的固件 Hold 生命周期仍照常执行。

`--plan`、`--robot-config`、`--sdk-root`、`--eno-root` 可以指定路径。`--output` 必须指向尚不存在的目录，防止覆盖已有记录。调用不带 `--execute` 时始终保持离线模式。

## 动作与检查

当前固定板中心为 base_link 中 `[1.25, 0.00, 0.95] m`，板竖直，长边水平；拍摄时相机至板中心约 0.50–0.90 m。旧近板方案和 1.80 m 板位均与当前布置不相同。导出的 `required_fixed_board` 保存完整板位，启动输出也打印板中心。当前仅双臂离线结果位于 `artifacts/arm_joints_only_v2/`，执行版本为 `arm_joints_only_v2`。旧 `cumulative_85/` 含腰部控制配置，已被此版本替代，不再作为执行输入；旧的 `near_board_1m/` 也已失效。


机器人需要已经处于规划的 pose2。启动时双臂各关节距零位须不超过 0.03 rad，双臂速度不超过 0.03 rad/s。脚本只对双臂进行 2 秒的小幅零位对齐，再等待 1 秒稳定。腰部姿态完全由用户在运行前设置并机械自锁，脚本不读取、验证或校正。规划中的 pose2 只用于离线几何校验，不能代替现场摆放。腰部、底盘和灵巧手均不注册控制器。

SW1 V2 双臂拆分模型与仿真整机模型的关节名称、轴、原点和限位逐项核对，按名字映射 14 个角度，不进行左右符号翻转。五次插值同时提供位置、速度和加速度。原轨迹速度上限为 0.35 rad/s，加速度上限为 0.60 rad/s²，默认 0.5 倍速后的峰值分别不超过 0.175 rad/s 和 0.15 rad/s²。

配置中的 PD 增益取自老化测试。原老化配置中异常放大的力矩限值未复制，改用不超过 V2 URDF 和正常 SDK 示例的限值。双臂峰值限制为 `[48, 48, 48, 18, 13, 13, 13] Nm`，额定限制为 `[48, 48, 48, 9.5, 7.7, 7.7, 7.7] Nm`。SDK 原有力矩和过载保护保留。没有腰部、IMU 或上身组合器的重力绑定；双臂沿用 SDK 的固定安装重力向量。

每周期检查双臂反馈是否有限且新鲜、驱动是否 Operation Enabled、温度、实测力矩、关节限位和跟随误差。反馈过期阈值为 0.5 秒，双臂跟随误差上限为 0.10 rad，双臂温度阈值为 75°C。沿用老化测试 50 ms 的唤醒延迟和回调执行预算，超限即退出控制流程。

到达拍摄点后，双臂位置误差须不超过 0.02 rad，双臂速度须不超过 0.03 rad/s，并连续满足 1 秒。中途不稳定会重新计时，额外等待超过 5 秒仍不满足则中止。Ctrl+C、驱动异常、跟随超限等情况会结束回放，调用 SDK 的固件 Hold 和关闭流程，失败会报错，异常时不自动走返回路径。

## 停点记录与图片采集

每个稳定停点输出一行 `capture_events.jsonl`，包含停点 ID、拟合/验证用途、期望关节角、14 个实测臂关节角及速度/力矩、反馈序号、时间戳和 `observed_T_body_gripper`。该变换仅使用双臂关节角和从 `body_face` 到 `arm_link7_l/r` 的固定模型链，`robot_reference_frame` 明确为 `body_face`。不再输出 `observed_T_base_gripper`，避免把未读取的腰部姿态冒充实测值。固定机身/台架下可在此参考系进行手眼标定；若需要整机 `base_link` 外参，须在离线阶段另行提供真实的固定 `T_base_body`。JSON 和正运动学计算仍在独立线程执行。

**停点事件不是相机曝光事件，本脚本尚未读取或保存真实相机图片。** 后续采集器需要在这些稳定停点关联真实图像和机器人反馈，不能把事件的主机时间戳直接当作图像曝光时间。离线记录明确标为 `synthetic_feedback: true`，不能作为真实标定数据。

每次运行还保存 `trajectory.json`、`source_robot_config.json`、`robot_config.json`、`arms_only_busi.yaml` 和 `run_report.json`。运行配置中的 bridge 路径指向本次目录的快照，执行前核验配置及 bridge 的哈希。导出文件明确记录 `controlled_groups` 为左右臂、`read_only_groups` 为空以及保留的整机 Hold 范围。按老化测试 `--no-telemetry` 的方式显式关闭整机原始 DDS 遥测，避免额外记录腰部和 IMU；本脚本仍写双臂停点日志。原仿真文件的 `simulation_only` 标记保留，转换结果标记 `hardware_validated: false`，运行报告区分完成、停止和失败。

当前轨迹仍来自名义 FOV、估计相机安装位置和固定板位，真实输出内参、光学安装、手部姿态与现场间隙还需实测核对。仿真复核 11,257 个路径姿态，包含手部的板平面保守间隙最小约 0.250 m，无新增穿透；仍包含原模型的装配重叠容差，不代表真机动力学已验证。左右各 48 张拟合图片的板面像素累计并集分别为 **85.80% / 85.66%**，含白边；单张面积约 7%–25%，内角点凸包累计覆盖约 70%–72%，这些指标分别统计。108 张仿真图均检出 88 个角点。真实采集后需要重算覆盖与标定结果。

## 离线测试

```bash
/home/tang/Project/Stark/stark_sdk_py/.venv/bin/python -m unittest discover \
  -s real/Wrist_calibration -p 'test_*.py'
```

测试使用仅含两个手臂的假控制器和反馈，不连接硬件。覆盖完整回放、驱动故障、起始臂姿态错误、中断、日志失败，以及缺少腰部/IMU 时仍能运行；任何外部重力源绑定会触发测试失败。原生帧测试用 g++ 编译 SDK 的真实 `bridge_domain.h`，检查启动、运动、停止三阶段未配置的腰部等槽位始终全零；不启动 bridge 进程。
