# SW1 V2 腕部相机标定仿真

运行产物统一保存在工程根目录的 `output/sim/Wrist_calibration/artifacts/`，不写入 `sim/Wrist_calibration/`。以下输出路径均相对工程根目录；终端会打印实际绝对路径。

头部相机观察末端小板的场景、轨迹和覆盖率预览已移至 [Head_calibration](../Head_calibration/README.md)。

## 当前：只采集腕部外参数据（1632×1264）

入口 `view_wrist_extrinsic_motion.py`，轨迹 `output/sim/Wrist_calibration/artifacts/wrist_extrinsic_20261126/trajectory.json`。
腕部相机刚性装在手腕上观察固定 Q12-800-60 大板；这是 eye-in-hand 布置。末端持 Q12-100-6 小板的头部任务仍在 `sim/Head_calibration`。

- 左右各 **40 张拟合 + 8 张验证**，共 **96 个停点**；先左臂、后右臂，非活动臂保持 pose2，最后双臂回 pose2。
- 每点连续稳定停留 **2 秒**；真机采集器在稳定满 **1 秒后**选择活动腕部相机的一张原生图。低帧率由采集命令配置。
- 大板中心仍为 `base_link` 中 **[1.25, 0, 0.95] m**，竖直、长边水平；相机至板中心约 **0.50–0.90 m**。
- 右臂 J6 正向上限 **22°**；其余关节留 0.04 rad 限位余量。名义速度上限 0.35 rad/s、加速度 0.60 rad/s²。
- 以完整、清楚的角点和多轴旋转/平移为选点目标；不再把内参采集的 85% 覆盖目标套用于外参轨迹。正式 K/D 留待离线阶段提供。
- 名义时长 **580.61 秒（9 分 41 秒）**；真机 `--speed 0.5` 为 **968.33 秒（16 分 8 秒）**，另加回零与稳定等待。

已核验 4,970 个路径采样姿态、96 张原生仿真图，每张均检测到 88 个对应角点；最小角点间距左 20.95 px、右 21.13 px。两侧均通过多轴运动检查，但这些检查不是连续碰撞证明或真实标定精度保证。相机安装位置和 FOV 仍采用现有名义模型，正式内参接入后需重新核对视野。

当前拟合图的**内角点凸包**累计覆盖率为左 **39.67%**、右 **36.94%**；包含白边的板面掩码覆盖为左 **53.24%**、右 **48.79%**。两种指标分别统计；验证图不参与累计。

```bash
cd /home/tang/Project/Hand_Eye_Calibration

# 本机整机、双腕图像与实时累计覆盖；Space 暂停，R 重播，Q 退出
env -u MUJOCO_GL /home/tang/Project/Stark/stark_sdk_py/.venv/bin/python \
  -m sim.Wrist_calibration.view_wrist_extrinsic_motion --speed 1

# 离屏快照，输出目录必须尚不存在
MUJOCO_GL=egl __EGL_VENDOR_LIBRARY_FILENAMES=/usr/share/glvnd/egl_vendor.d/10_nvidia.json \
  /home/tang/Project/Stark/stark_sdk_py/.venv/bin/python \
  -m sim.Wrist_calibration.view_wrist_extrinsic_motion --start-at 200 \
  --snapshot /tmp/wrist_extrinsic_preview

# 从原候选池重新筛选和验证；保留当前结果，使用新的目录
MUJOCO_GL=egl __EGL_VENDOR_LIBRARY_FILENAMES=/usr/share/glvnd/egl_vendor.d/10_nvidia.json \
  /home/tang/Project/Stark/stark_sdk_py/.venv/bin/python \
  -m sim.Wrist_calibration.plan_wrist_extrinsic_motion \
  --output /home/tang/Project/Hand_Eye_Calibration/output/sim/Wrist_calibration/artifacts/wrist_extrinsic_rebuild
```

实时预览缩小显示，覆盖计数始终使用 **1632×1264** 原生像素网格。上排是两个腕部当前视图，下排是已完成拟合停点的角点凸包累计；灰 0、红 1、橙 2、黄 3、绿 ≥4 次。移动帧和验证帧不计入；重播会清空重计。`preview_final/preview.png` 为本次快照。

`trajectory.json` 保存每点关节角、`T_body_face_gripper`、拟合/验证用途、原生检测角点以及模型/源码/图片哈希。真实采集使用同级 `real/Wrist_calibration/wrist_extrinsic_capture.py`，运行结束后生成独立的实拍覆盖率图；仿真图不作为实测数据。

## 旧方案：内外参联合采集预览

以下为保留的 640×480、108 停点联合采集方案，旧入口仍使用这套数据。它不替代上面的原生分辨率外参采集入口。

## 双腕相机与固定大标定板

此前规划文件为 `output/sim/Wrist_calibration/artifacts/calibration_motion/trajectory.json`，版本 `board_facing_v3_cumulative`。目标是**左右相机各自整组拟合图片的板面累计覆盖率 ≥85%**，每侧超过 30 张。累计覆盖用实际渲染的板面分割掩码逐像素求并集，各自除以完整的 640×480 画面；包含白边，排除支架和背景。左右图不相加，重复覆盖不重复计数，6 张独立验证图不参与达标判断。

## 固定板位和机器人

- Q12-800-60：800×600 mm，格长 60 mm，12×9 格，11×8 内角点。
- 板中心在 `base_link` 坐标系为 **[1.25, 0.00, 0.95] m**，即基座前方 1.25 m、左右居中、中心高 0.95 m；板面竖直，长边水平，底边和顶边分别为 z=0.65/1.25 m。
- 基座和腰部固定，腰部采用 SDK pose2 `[0.6, -0.7, 0, 0] rad`；双臂从零位开始、结束。
- 拍摄时光学中心到板中心约 **0.50–0.90 m**；完整运动过程中约 0.50–0.925 m。旧近板方案的 0.28–0.40 m 已不再使用。
- 手部只在腕部图像中隐藏，整机预览和碰撞检查仍保留手部。

## 验证结果

| 项目 | 左腕 | 右腕 |
| --- | ---: | ---: |
| 拍摄数量 | 54（48 拟合 + 6 验证） | 54（48 拟合 + 6 验证） |
| **拟合图板面累计覆盖率** | **85.8024%** | **85.6611%** |
| 累计板面像素 / 307,200 | 263,585 | 263,151 |
| 内角点凸包累计覆盖率（另一个指标） | 70.45% | 71.66% |
| 单张可见板面占比 | 7.28%–24.51% | 7.48%–23.52% |
| 拍摄时相机至板中心距离 | 0.503–0.899 m | 0.503–0.899 m |
| 运动与归位时间 | 268.07 s | 318.56 s |

顺序是左臂拍摄并归位，再右臂拍摄并归位；非活动手臂保持 pose2。先用掩码覆盖增量和位姿多样性选择停点，再按可行的近邻关节路径安排访问顺序，拟合图全部拍完后才拍验证图。不宜直接相连的姿态经 pose2 过渡，当前共 115 段、108 个拍摄停点、5 次中间归位，合计 **586.63 s（约 9 分 47 秒）**。图像文件的 ID 保持选点时的唯一身份，`capture.index` 是重排后的拍摄序号。

采用五次平滑插值，每个停点起止速度、加速度为零；速度上限 0.35 rad/s，加速度上限 0.60 rad/s²，拍摄停留 1 秒。真机适配器默认半速，加上初始对齐约 **17 分 46 秒**，另计实际稳定等待；此处未运行硬件。

最终复核 **11,257 个全路径姿态**，最大相邻关节步长 0.014995 rad；基座、腰部、板和非活动手臂固定，无新增网格穿透。板面法向上的机器人网格包围盒保守间隙最小约 **0.250 m**，包含手部。初始模型原有 4 处装配重叠，允许原深度增加最多 0.5 mm；这些采样检查不等于连续碰撞证明或真机动力学验证。

全部 **108 张**原始渲染图都检出 **88 个内角点**，与该关节姿态的相机投影一一对应，最大误差小于 1.5 px。完整外框使用 128 个边界采样点检查，避免鱼眼曲边在四个顶点入镜时仍被裁切。

## 相机和动作约束

相机始终刚性安装在 URDF 腕部外壳上，采用估计的镜头位置及外壳 −Z 光轴。整机的蓝线与实际渲染光轴使用同一变换，相机不独立追踪标定板。沿用用户提供的 161°/129°/197° 名义 FOV 和现有径向投影；没有裁剪、缩放或改变 FOV 来提高覆盖率。

为让固定的远板扫过画面四周，允许板中心偏离光轴最多 60°、图像滚转 ±70°；光轴仰角限制在 −30° 至 +35°，仍拒绝旧轨迹朝下约 62° 的姿态。候选停点另留 1° 角度余量。整个采样运动都要求板完整入镜、无遮挡、距离和关节/碰撞检查通过。这些约束共享于仿真和真机离线读取器 `camera_geometry.py`，真机读取器还会从 URDF 与关节角重新计算光轴。

**85% 是板面像素并集，不是角点覆盖率或标定精度。** 当前内角点凸包累计覆盖为约 70%–72%，表中分别列出。镜头位置、传感器滚转及径向模型仍是估计；真实矫正输出的 K、畸变和裁剪尚未接入。因此上述结果是现有模型的仿真结果，真实采集后应重新检测角点、统计覆盖并求解内外参。

## 运行和查看

```bash
cd /home/tang/Project/Hand_Eye_Calibration/sim/Wrist_calibration

# 整机和双腕实时预览；Space 暂停，R 重播，S 保存，Q 关闭
# --speed 2 仅改变仿真播放速度；默认真实时间播放
env -u MUJOCO_GL /home/tang/Project/Stark/stark_sdk_py/.venv/bin/python \
  view_calibration_setup.py --trajectory ../../output/sim/Wrist_calibration/artifacts/calibration_motion/trajectory.json

# 复核路径、图像、掩码和累计覆盖，不连接硬件
/home/tang/Project/Stark/stark_sdk_py/.venv/bin/python verify_calibration_motion.py
/home/tang/Project/Stark/stark_sdk_py/.venv/bin/python plot_cumulative_coverage.py

# 可复现生成；必须指定一个尚不存在的新输出目录
MUJOCO_GL=egl /home/tang/Project/Stark/stark_sdk_py/.venv/bin/python \
  plan_calibration_motion.py --board-center 1.25 0 0.95 --sample-power 19 \
  --output ../../output/sim/Wrist_calibration/artifacts/cumulative_rebuild
```

实时窗口每侧分别显示 `SINGLE`（当前单帧板面积）、`FIT UNION xx%/85% (n)`（当前播放时刻已完成的 n 个拟合停点的累计覆盖）和完整外框状态。累计值只读取保存的停点掩码，不把移动过程帧或另一只相机计入。暂停、跳转和重播均按时间重新取累计值。

当前产物均在 `output/sim/Wrist_calibration/artifacts/calibration_motion/`：

- `trajectory.json`、`sw1_v2_motion_scene.xml`：轨迹和固定场景。
- `captures/{left,right}`、`masks/{left,right}`：各侧原始图片与对应掩码；JSON 保存 SHA256。
- `cumulative_coverage.png/json`：两侧覆盖图、增长曲线及精确像素计数。
- `board_setup_overview.png`、`setup_cameras/`：固定 pose2 下的板位和双腕视图。
- `validation_report.json`：最终路径和图像复核结果。

`search_board_layout.py` 比较 9 组较远板位，以左右各自累计投影覆盖估计评分，结果保存在 `output/sim/Wrist_calibration/artifacts/cumulative_board_layout_search.json`。粗搜索只用于筛选；当前 [1.25, 0, 0.95] 板位随后以每臂 524,288 个样本、实际图片和分割掩码验证。旧近板方案保存在 `output/sim/Wrist_calibration/artifacts/calibration_motion_near_20261123/`，早期 1.80 m 方案在 `calibration_motion_far_20261123/`；均不是当前回放和真机适配器的输入。

真机代码位于同级 `real/Wrist_calibration/`，默认只做离线转换和虚拟反馈验证。真机适配器仅注册、下发双臂 14 个关节，腰部须已处于 pose2 并机械自锁；不读取腰部电机；仅只读机身 IMU 用于双臂重力补偿。旧入口的基座变换使用固定腰部 pose2 假设。其专用 bridge 不配置腰部槽位，SDK 固定整机帧中的腰部字段为零，但整机固件 Hold 启停保护仍保留。最新离线导出位于 `output/real/Wrist_calibration/arms_only_cumulative_85/`。
