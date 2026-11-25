# SW1 V2 标定仿真

## 当前硬件：按实物照片安装掌侧小标定板

`view_end_board_setup.py` 按 2026-11-25 提供的两张实物照片更新：**保留灵巧手、移除腕部相机，在掌侧安装灰色包边框和 Q12-100-6**。另一侧按镜像装配。基座和腰部固定在 SDK pose2，双臂保持 pose2 零位。标定板是手腕的固定子体，随关节运动，不跟随观察视角。

- 图案：12×9 格、11×8 内角点，格宽 6 mm，图案尺寸 72×54 mm。
- 板外形改为 **100×100 mm**：照片棋盘透视归一后的外框接近正方形，也符合 [Q12-100-6 目录尺寸](https://www.dfoptic.com/in-stock-standards-product/152.html)。这是依据照片和型号的选择，尚非实物测量；需要沿用先前的矩形尺寸可加 `--board-size-mm 110 80`。
- 支架采用灰色腕部抱箍、两条短连接臂、圆角包边框、上下分体锁扣和靠腕端的两颗黑色螺钉，替换此前的轴向圆盘/40 mm 支柱方案。框外形约 112×112 mm，可见开口约 92×92 mm，框厚暂取 7 mm。
- **板面平行手掌，12 格方向跨手掌宽度，9 格方向沿手指方向**。pose2 下两侧板面朝双臂之间；整机单个观察视角只能同时看到一面的正面和另一面的背面。左右末端近景分别从各自掌侧观察。
- 板中心在 `l_wrist` / `r_wrist` 局部坐标系中暂取 **[-8, -38, -65] / [-8, +38, -65] mm**。这是照片比例估计；38 mm 是距手腕坐标原点的侧向偏移，不是距手掌表面的净间隙。板坐标原点为图案中心，Z 指向板内，X 沿 12 格方向、Y 沿 9 格方向。
- 手部使用 SDK 原有张开姿态，黑色仅示意手套，没有重建布料和照片中的精确手指姿态。安装位置、板厚（暂取 2 mm）、孔距和另一侧的镜像关系均待实测；当前模型仅用于布局和运动学预览，没有标定新增件的质量、惯量或碰撞参数。

导出的 `setup.json` 标记版本 `photo_palm_holder_v2`、照片来源和未测量项，并记录 `T_arm_link7_board` 与 `T_wrist_board_estimated`。这些变换是仿真安装假设，不能作为真机手眼标定的已知真值。

打开当前配置的 MuJoCo 交互窗口：

```bash
env -u MUJOCO_GL /home/tang/Project/Stark/stark_sdk_py/.venv/bin/python \
  /home/tang/Project/Hand_Eye_Calibration/sim/Wrist_calibration/view_end_board_setup.py
```

`--view left_mount`、`--view right_mount` 或 `--view mount_side` 可以直接打开近景。鼠标可旋转和缩放；关闭窗口退出。

保存整机、左右末端、安装侧视四张图，以及可重复载入的场景 XML 和尺寸/变换 JSON：

```bash
MUJOCO_GL=egl /home/tang/Project/Stark/stark_sdk_py/.venv/bin/python \
  /home/tang/Project/Hand_Eye_Calibration/sim/Wrist_calibration/view_end_board_setup.py \
  --render-dir /home/tang/Project/Hand_Eye_Calibration/sim/Wrist_calibration/artifacts/end_board_photo_setup
```

旧轴向安装示意保留在 `artifacts/end_board_setup/`，照片修订版位于 `artifacts/end_board_photo_setup/`。该入口只展示安装布局。下面的轨迹与覆盖率结果对应此前“腕部相机看固定大板”的硬件；更换为末端持板后，需要按实际外部相机的位置重新规划采集轨迹。

## 此前配置：双腕相机与固定大标定板

此前规划文件为 `artifacts/calibration_motion/trajectory.json`，版本 `board_facing_v3_cumulative`。目标是**左右相机各自整组拟合图片的板面累计覆盖率 ≥85%**，每侧超过 30 张。累计覆盖用实际渲染的板面分割掩码逐像素求并集，各自除以完整的 640×480 画面；包含白边，排除支架和背景。左右图不相加，重复覆盖不重复计数，6 张独立验证图不参与达标判断。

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
  view_calibration_setup.py --trajectory artifacts/calibration_motion/trajectory.json

# 复核路径、图像、掩码和累计覆盖，不连接硬件
/home/tang/Project/Stark/stark_sdk_py/.venv/bin/python verify_calibration_motion.py
/home/tang/Project/Stark/stark_sdk_py/.venv/bin/python plot_cumulative_coverage.py

# 可复现生成；必须指定一个尚不存在的新输出目录
MUJOCO_GL=egl /home/tang/Project/Stark/stark_sdk_py/.venv/bin/python \
  plan_calibration_motion.py --board-center 1.25 0 0.95 --sample-power 19 \
  --output artifacts/cumulative_rebuild
```

实时窗口每侧分别显示 `SINGLE`（当前单帧板面积）、`FIT UNION xx%/85% (n)`（当前播放时刻已完成的 n 个拟合停点的累计覆盖）和完整外框状态。累计值只读取保存的停点掩码，不把移动过程帧或另一只相机计入。暂停、跳转和重播均按时间重新取累计值。

当前产物均在 `artifacts/calibration_motion/`：

- `trajectory.json`、`sw1_v2_motion_scene.xml`：轨迹和固定场景。
- `captures/{left,right}`、`masks/{left,right}`：各侧原始图片与对应掩码；JSON 保存 SHA256。
- `cumulative_coverage.png/json`：两侧覆盖图、增长曲线及精确像素计数。
- `board_setup_overview.png`、`setup_cameras/`：固定 pose2 下的板位和双腕视图。
- `validation_report.json`：最终路径和图像复核结果。

`search_board_layout.py` 比较 9 组较远板位，以左右各自累计投影覆盖估计评分，结果保存在 `artifacts/cumulative_board_layout_search.json`。粗搜索只用于筛选；当前 [1.25, 0, 0.95] 板位随后以每臂 524,288 个样本、实际图片和分割掩码验证。旧近板方案保存在 `artifacts/calibration_motion_near_20261123/`，早期 1.80 m 方案在 `calibration_motion_far_20261123/`；均不是当前回放和真机适配器的输入。

真机代码位于同级 `real/Wrist_calibration/`，默认只做离线转换和虚拟反馈验证。真机适配器仅注册、下发双臂 14 个关节，腰部须已处于 pose2 并机械自锁；腰部位姿和机身 IMU 只读，用于漂移检查、重力补偿及手眼变换计算。其专用 bridge 不配置腰部槽位，SDK 固定整机帧中的腰部字段为零，但整机固件 Hold 启停保护仍保留。最新离线导出位于 `real/Wrist_calibration/artifacts/arms_only_cumulative_85/`。
