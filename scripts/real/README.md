# 真机标定动作回放

参考机器上使用的 `stark_eno_test/durability/real_arm/sw1_arm_load_test.py`，
直接复用其 `durability/common/_hardware.py` 启动检查。默认只检查文件；加 `--execute`
才连接硬件。使用 SDK 原有 `.venv`。

之前的 `stark_calibration` 包检查和自定义预检适配器已移除：它们不是参考台架程序的运行依赖。
驱动/Hold 检查只验证启动条件，不证明标定轨迹无碰撞或适配当前台架。
本版本完成离线测试，尚未连接真机；不包含相机采图和手眼求解。

## 文件与启动顺序

- `play_calibration_motion.py`：计划/配置离线检查、五次插值、逐点停稳、日志和命令行入口。
- `hardware_session.py`：加载台架公共模块、启动交接、双臂反馈检查及关闭资源。
- `motion.py`：向量校验、插值计时、反馈新鲜度/跟踪误差/力矩检查。
- `robot.example.json`：台架双臂配置示例。
- `policy.example.json`：速度、加速度、超时与停稳阈值。

实际执行顺序：

1. 检查轨迹模型哈希、左右臂关节顺序/限位、目标和控制配置。
2. 等待有效 `rt/lowstate`，确认两臂 14 个驱动就绪。
3. 查询控制模式，要求现场已经切到 `pc_control`；脚本不自动切模式或抢占控制权。
4. 注册 `left_arm`、`right_arm`，核对注册列表与运行时 kp/kd。
5. 等待两臂更新的反馈 tick，以及 bridge 日志确认 firmware Hold 交接完成。
6. 复查驱动连续稳定，重新读取两臂反馈，确认静止并保存保持位置。
7. 选定臂必须处于计划的 `start_rad` 附近，随后逐点运行；另一臂保持实测启动位置。

仅注册双臂，不创建腰、底盘或媒体控制器。不要与占用相同控制槽的程序同时运行。

## 配置来源

`robot.example.json` 保留台架 `sw1_arm_pose_switch_config.json` 的双臂配置：
kp 为 `[400,400,400,400,200,200,200]`，kd 为 `[5,5,5,5,5,5,5]`，
保留 `friction_enabled=false`、空 `dynamics_parameters` 和原模型路径。
台架原文件没有显式力矩限值；本示例从 SDK 的 `example/cfg/quick_start_config.json`
补入 `torque_max_limit`、`torque_rated_limit`，**需要按实际关节、拆手载荷核对**。
脚本不接受缺失的力矩限值，避免使用 SDK 极大的默认值；自定义配置的 kp/kd 与保护参数
按文件保留，不替换成测试程序中的运动速度。

配置中的相对模型、网格和非空动力学参数路径以 SDK 根目录解析；可填写绝对路径。
默认 SDK 和台架目录为本项目同级的 `Stark/stark_sdk_py`、`Stark/stark_eno_test`。
台架代码换位置时用 `--bench-root /实际路径/stark_eno_test`。

## 离线运行

在 `/home/tang/Project/Hand_Eye_Calibration` 下执行：

```bash
# 若尚未导出候选轨迹
/home/tang/Project/Stark/stark_sdk_py/.venv/bin/python scripts/sim/export_real_plan.py

/home/tang/Project/Stark/stark_sdk_py/.venv/bin/python scripts/real/play_calibration_motion.py \
  --plan artifacts/real_candidate.json \
  --config scripts/real/robot.example.json \
  --policy scripts/real/policy.example.json \
  --arm left
```

不加 `--execute` 不导入 SDK 或台架硬件模块、不创建控制器、不连接 DDS。
右臂检查改为 `--arm right`。计划是具名关节角，不是模拟器全身 qpos。

候选轨迹仍基于原仿真假设：拆手、相机内侧偏移 60 mm、70° 水平视场角、800×600 mm
标定板，以及腰部姿态 `[0.6,-0.6,0.1,0]`。双臂台架的安装方向、重力方向、载荷、相机偏移、
板位置和另一臂停放位置需要与现场匹配。限位检查没有涵盖碰撞、安装偏差或动力学验证。

## 现场执行

确认配置与路径适合现场、两臂静止、选定臂已通过现有操作方式就位到 `start_rad`，
并将控制模式切到 `pc_control` 后：

```bash
/home/tang/Project/Stark/stark_sdk_py/.venv/bin/python scripts/real/play_calibration_motion.py \
  --plan artifacts/real_candidate.json \
  --config scripts/real/robot.example.json \
  --policy scripts/real/policy.example.json \
  --arm left --execute --interface eth0 \
  --log artifacts/real_motion/left_run_001.jsonl
```

`eth0` 替换为实际网卡。每次使用新日志名；右臂单独运行并使用另一个日志名。
当前没有自动从任意位置接近起点的动作；起点误差超过默认 0.03 rad 会退出。
另一臂保持其真实启动位置，不会自动移动到仿真中的另一臂位置。

标定运动默认 0.15 rad/s、0.3 rad/s²，段长至少 5 秒；每段五次插值，停点连续稳定
1 秒后记录并进入下一点。这些是示例参数，需要现场确认。
两臂持续检查有限反馈、关节限位、速度、力矩、tick 更新和跟踪误差；任何一臂异常都会退出。
调度超时检查覆盖运动、停稳和最终保持。SDK 内部保护保持启用。

完成后保持末点。Ctrl+C 或 SIGTERM 触发 SDK 关闭，不自动归零、回起点或退回 park；
异常也不追加返程动作。关闭期间忽略重复退出信号，避免打断清理。
`close()` 不是物理急停保证，通信异常时的停止行为仍由固件及现场停止机制决定。

日志输出：

- `*.run.json`：计划、有效双臂配置、策略、模型哈希，启动失败时也保留。
- `*.bridge.log`：SDK bridge 日志，用于检查 Hold 交接。
- `*.jsonl`：逐点停稳事件，包含目标及活动臂实测 q/dq/torque/tick、单调时钟。

停点事件不代表已经采图，也不能证明相机时间同步完成。错误原因输出到终端日志。
