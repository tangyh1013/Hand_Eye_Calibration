# SW1 V2 腕部相机标定 sim-to-real

真机入口为 `sim_to_real.py`，从 `../../sim/Wrist_calibration/artifacts/calibration_motion/trajectory.json` 读取已规划的轨迹。本目录负责关节运动和停点记录，仿真与渲染仍在 `sim/Wrist_calibration/`。

控制流程参考 `/home/tang/Project/Stark/stark_eno_test/durability/real_arm/sw1_arm_load_test.py` 和 `sw1_arm_pose_switch_enoa1.py`，直接复用 `durability/common` 中的 DDS 启动检查、控制权切换、时序预算和遥测收尾。当前实现已通过离线和模拟硬件测试，尚未在真机上执行。

当前只接受 `board_facing_v3_cumulative` 轨迹。离线转换按关节角和 URDF 重算运动段相机朝向，检查板中心偏角 ≤60°、仰角 −30° 至 +35°、滚转 ±70°、相机至板中心距离 0.50–0.95 m，不会信任文件中声称的相机位姿。允许横向扫视和滚转，是为了使远板覆盖画面四周；旧轨迹朝下约 62° 的姿态仍会被拒绝。几何约束共享自 `sim/Wrist_calibration/camera_geometry.py`。这些是名义安装与 pose2 下的离线检查，不代表真机光轴已经实测。

## 文件

| 文件 | 用途 |
| --- | --- |
| `sim_to_real.py` | 离线验证、真机启动、200 Hz 下发与日志 |
| `sim_to_real_plan.py` | 关节映射、模型/限值检查、五次插值与正运动学 |
| `sim_to_real_runtime.py` | 反馈检查、到位判定与连续静止计时 |
| `robot_config.json` | SW1 V2 双臂、腰部和上身重力/负载绑定配置 |
| `test_sim_to_real.py` | 不连接硬件的单元与流程测试 |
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

# 真机执行。direct 模式要求 local_controller 和其他 LowCmd 发布者已停止
/home/tang/Project/Stark/stark_sdk_py/.venv/bin/python \
  real/Wrist_calibration/sim_to_real.py eth0 --execute --arm both --speed 0.5
```

`--arm` 可选 `left`、`right`、`both`。默认先左臂 54 点并归位，再右臂 54 点并归位。两侧各 48 个拟合停点、6 个独立验证停点；不宜直接连接的停点经 pose2 过渡，当前合计 115 段。`--speed` 范围为 `(0, 1]`，默认 0.5，仅延长运动段，保持每个拍摄点至少连续稳定 1 秒。默认完整时间加初始对齐约 17 分 46 秒，另计实际到位等待。

如果使用运行中的 local_controller 管理控制权，显式增加 `--control-mode handoff`。该模式调用老化测试的 `acquire_pc_control`，在关闭 PC 控制器后调用 `return_to_local_hold`。默认 `direct` 与原 `enoa1` 入口的前提相同，不调用 local_controller API，不会替用户终止其他控制进程。

`--plan`、`--robot-config`、`--sdk-root`、`--eno-root` 可以指定路径。`--output` 必须指向尚不存在的目录，防止覆盖已有记录。调用不带 `--execute` 时始终保持离线模式。

## 动作与检查

当前固定板中心为 base_link 中 `[1.25, 0.00, 0.95] m`，板竖直，长边水平；拍摄时相机至板中心约 0.50–0.90 m。旧近板方案和 1.80 m 板位均与当前布置不相同。导出的 `required_fixed_board` 保存完整板位，启动输出也打印板中心。当前离线结果位于 `artifacts/cumulative_85/`；旧的 `near_board_1m/` 已标记失效。


机器人需要已经处于规划的 pose2。启动时双臂各关节距零位须不超过 0.03 rad，腰部距 `[0.6, -0.7, 0, 0] rad` 须不超过 0.03 rad，并且所有参与关节速度不超过 0.03 rad/s。脚本只对双臂进行 2 秒的小幅零位对齐，再等待 1 秒稳定。腰部持续保持启动时的实测位置，不自动抬腰或从其他姿态寻找进入路径。底盘和灵巧手不注册控制器。

SW1 V2 双臂拆分模型与仿真整机模型的关节名称、轴、原点和限位逐项核对，按名字映射 14 个角度，不进行左右符号翻转。五次插值同时提供位置、速度和加速度。原轨迹速度上限为 0.35 rad/s，加速度上限为 0.60 rad/s²，默认 0.5 倍速后的峰值分别不超过 0.175 rad/s 和 0.15 rad/s²。

配置中的 PD 增益取自老化测试。原老化配置中异常放大的力矩限值未复制，改用不超过 V2 URDF 和正常 SDK 示例的限值。双臂峰值限制为 `[48, 48, 48, 18, 13, 13, 13] Nm`，额定限制为 `[48, 48, 48, 9.5, 7.7, 7.7, 7.7] Nm`。腰部峰值限制为 `[194, 194, 102, 61] Nm`，额定限制为 `[83, 83, 49, 49] Nm`。SDK 原有力矩和过载保护保留，上身组合器负责腰部与双臂的重力和负载绑定。

每周期检查反馈是否有限且新鲜、驱动是否 Operation Enabled、温度、实测力矩、关节限位、跟随误差与腰部漂移。反馈过期阈值为 0.5 秒，跟随误差上限为 0.10 rad，腰部漂移上限为 0.03 rad，温度阈值为 75°C。沿用老化测试 50 ms 的唤醒延迟和回调执行预算，超限即退出控制流程。

到达拍摄点后，双臂位置误差须不超过 0.02 rad，双臂及腰部速度须不超过 0.03 rad/s，并连续满足 1 秒。中途不稳定会重新计时，额外等待超过 5 秒仍不满足则中止。Ctrl+C、驱动异常、跟随超限等情况会结束回放，调用 SDK 的固件 Hold 和关闭流程，失败会报错，异常时不自动走返回路径。

## 停点记录与图片采集

每个稳定停点输出一行 `capture_events.jsonl`，包含左右相机对应的停点 ID、拟合/验证用途、期望关节角、18 个实测关节角及速度/力矩、反馈序号、来源时间戳和 `observed_T_base_gripper`。后者使用实测腰部与手臂角度进行 URDF 正运动学计算，含义为将 `arm_link7_l` 或 `arm_link7_r` 坐标变换到 `base_link`。文件写入和正运动学计算在独立线程执行。

**停点事件不是相机曝光事件，本脚本尚未读取或保存真实相机图片。** 后续采集器需要在这些稳定停点关联真实图像和机器人反馈，不能把事件的主机时间戳直接当作图像曝光时间。离线记录明确标为 `synthetic_feedback: true`，不能作为真实标定数据。

每次运行还保存 `trajectory.json`、`robot_config.json` 和 `run_report.json`。真实模式另启用老化测试相同的遥测，记录 `rt/lowcmd` 与 `rt/lowstate`。原仿真文件的 `simulation_only` 标记保留，转换结果标记 `hardware_validated: false`，运行报告区分完成、停止和失败。

当前轨迹仍来自名义 FOV、估计相机安装位置和固定板位，真实输出内参、光学安装、手部姿态与现场间隙还需实测核对。仿真复核 11,257 个路径姿态，包含手部的板平面保守间隙最小约 0.250 m，无新增穿透；仍包含原模型的装配重叠容差，不代表真机动力学已验证。左右各 48 张拟合图片的板面像素累计并集分别为 **85.80% / 85.66%**，含白边；单张面积约 7%–25%，内角点凸包累计覆盖约 70%–72%，这些指标分别统计。108 张仿真图均检出 88 个角点。真实采集后需要重算覆盖与标定结果。

## 离线测试

```bash
/home/tang/Project/Stark/stark_sdk_py/.venv/bin/python -m unittest discover \
  -s real/Wrist_calibration -p test_sim_to_real.py
```

测试使用内存中的假控制器验证正常结束、驱动故障、起始姿态错误和中断后的关闭顺序，不会实例化真实 Robot 或建立 DDS 连接。
