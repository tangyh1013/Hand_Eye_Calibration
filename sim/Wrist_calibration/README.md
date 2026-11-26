# SW1 V2 标定仿真

## 当前修正轨迹：右手持板，J6 正向留余量

2026-11-26 真机记录在第 058 点出现 J6 目标 +30.12°、实测约 +25.37° 且估算力矩持续约 16 Nm 的受限现象。物理原因尚待现场确认，当前先使用 **+22° 临时规划上限**，保留 158 个拍照点（149 拟合、9 验证），每点 2 秒。所有连接重新检查，4,127 个路径采样通过；316 张原生分辨率图像均复核到 88 个内角点。最大 J6 目标为 +21.57°。

当前文件位于 `artifacts/head_right_motion_j6_limited/`。左右累计板面覆盖率分别为 **86.81% / 86.39%**，角点凸包覆盖率为 **50.33% / 47.91%**。图像与模型假设相同的保留点复用原始图片及哈希；移动路径重新检查，未放宽碰撞或关节约束。原始 172 点版本保留供对照，真机入口会拒绝该宽范围版本。

```bash
# 默认加载修正后的轨迹，并显示实时覆盖率
env -u MUJOCO_GL /home/tang/Project/Stark/stark_sdk_py/.venv/bin/python \
  /home/tang/Project/Hand_Eye_Calibration/sim/Wrist_calibration/view_head_camera_motion.py \
  --speed 4
```

对应 real 默认入口也使用修正后的轨迹，半速约 20 分 29 秒，另加启动及稳定等待。生成过程在 `replan_head_camera_site_limits.py`，约束在 `head_camera_site_limits.py`；重新生成时 `--output` 必须指定新目录。此限制是基于实测停滞留出的规划余量，不能解释为已查明机械极限或已完成真机验证。

## 原始仿真轨迹：修正前，仅供对照

`view_head_camera_motion.py` 同时打开 MuJoCo 整机窗口和覆盖率窗口。后者上排为左右头部相机实时图像，下排为各自累计覆盖次数图：**灰 0 次、红 1 次、橙 2 次、黄 3 次、绿 ≥4 次**。每个拟合拍摄停点结束后才累加一次；移动过程、验证图片和另一只相机均不混入统计。暂停不会重复计数，重播会清零并按新进度累积。

```bash
env -u MUJOCO_GL /home/tang/Project/Stark/stark_sdk_py/.venv/bin/python \
  /home/tang/Project/Hand_Eye_Calibration/sim/Wrist_calibration/view_head_camera_motion.py \
  --trajectory /home/tang/Project/Hand_Eye_Calibration/sim/Wrist_calibration/artifacts/head_right_motion/trajectory.json \
  --speed 4
```

`--speed 4` 为四倍速预览，默认 `--speed 1`。**Space 暂停/继续，R 重播，C 切换板面/角点凸包热图，S 保存当前面板，Q 退出**。可用 `--start-at 秒数 --paused` 在指定时刻查看，`--coverage-layer corners` 默认显示角点凸包；加 `--snapshot /绝对路径/preview.png` 可无窗口保存面板（无显示环境需设置 `MUJOCO_GL=egl`）。

当前生成 **160 个拟合停点 + 12 个验证停点**，每路 172 张原生分辨率图像，轨迹共 **774.57 s（约 12 分 55 秒）**。保存场景重新载入后复核了 4,681 个路径采样；全部 344 张图像均检出并匹配 88 个内角点。

| 累计覆盖指标 | 左头部相机 | 右头部相机 |
| --- | ---: | ---: |
| 可见板面并集（含白边） | **87.55%** | **87.73%** |
| 检测内角点凸包并集 | **52.59%** | **50.25%** |

两项指标在实时面板中分别显示；热图色阶表示当前所选区域被有效拟合图片覆盖的次数。板面覆盖率与角点分布范围、最终标定精度是不同指标。

- 场景只有 `arm_j1_r` 至 `arm_j7_r` 七个自由度。左臂、腰、头部固定在 pose2；起点和终点均为右臂 pose2 零位。标定板和相机始终刚性连接到各自安装处。
- 按用户提供的 **1632×1264、HFOV 161° / VFOV 129° / DFOV 197°** 建立名义鱼眼投影。由于尚无真实 K/畸变参数，它不是已标定的成像模型。交互预览降低渲染分辨率以改善帧率；所有保存的采集图片、掩码及覆盖统计均使用原始分辨率。
- 头部 URDF 标记为 CMOS 中心，位于未开镜头孔的头部网格内约 19.99 mm。仿真镜头光心沿相机壳体 +X 固定前移 **22 mm**，使其位于表面外约 2 mm；朝向不变。这是待实测的装配假设，保留了头部、手部和支架的遮挡检查。
- 每个停点要求两路相机都能完整拍到板，外边界留 8 px 余量、所有 88 个角点无遮挡、相邻角点至少 5 px、板面入射角不超过 60°，相机至板中心距离限 0.18–0.85 m。原始渲染图再用 OpenCV SB 检测全部角点；检测在预测目标 ROI 内进行，不缩放像素。
- 搜索以两路相机各自的累计板面覆盖增量和位姿多样性选点，拟合图片不少于 96 张，另留 12 张验证图片。覆盖掩码包含板的白边，排除灰色包边框；另报角点凸包累计覆盖率。有限搜索不保证全局最优，也不把覆盖率当作标定精度。
- 路径使用五次平滑插值，关节速度上限 0.30 rad/s、加速度上限 0.50 rad/s²，每个采集停点保持 1.5 s。连接失败时搜索绕行；最终以不大于 0.0175 rad 的关节步长复核路径。检查沿用模型原有的两处凸包装配重叠，允许原重叠增加不超过 0.5 mm；不能视为连续碰撞或真机动力学验证。

产物位于 `artifacts/head_right_motion/`：`trajectory.json`、`scene.xml`、`captures/{left,right}/`、`masks/{left,right}/`、`coverage_dashboard.png`、`coverage_counts_{left,right}.npy`、`corner_coverage_counts_{left,right}.npy`、`validation_report.json` 和 `report.md`。`live_coverage_preview.png` / `live_corner_coverage_preview.png` 是完成拟合采集后的两种面板截图。实时面板校验掩码哈希，确保播放统计对应已验证的图片。

对应的真机转换入口为 `../../real/Wrist_calibration/head_camera_sim_to_real.py`，只控制右臂，保留全部 172 个拍照点，将每点停留改为 **连续稳定 2 秒**，默认半速运动。仿真源文件仍保留 1.5 秒停留和 `simulation_only` 标记。转换器会重建几何、重新检查路径，默认只做离线回放；命令与日志说明见 `../../real/Wrist_calibration/README.md`。新的真实轨迹尚未经过硬件执行验证。

从候选缓存重新生成（输出必须是新目录）：

```bash
MUJOCO_GL=egl /home/tang/Project/Stark/stark_sdk_py/.venv/bin/python \
  /home/tang/Project/Hand_Eye_Calibration/sim/Wrist_calibration/plan_head_camera_motion.py \
  --candidates /home/tang/Project/Hand_Eye_Calibration/sim/Wrist_calibration/artifacts/head_right_motion/candidates.npz \
  --output /home/tang/Project/Hand_Eye_Calibration/sim/Wrist_calibration/artifacts/head_right_rebuild
```

不使用缓存时，可指定 `--sample-power 22` 搜索 4,194,304 组关节姿态。缓存载入也会按当前几何重新验证。当前候选池还在首批 89 个有效停点附近，以 0.025/0.06/0.12/0.24 rad 的高斯扰动搜索 131,072 次，补充全局采样遗漏的边缘姿态；实现为 `refine_head_camera_candidates.py`，总搜索次数为 4,325,376。

生成过程逐组保存原图、掩码及 `captures/NNN.json`，中断后可用同一输出目录加 `--resume` 继续。恢复会验证图片/掩码哈希、原生像素角点、当前板位/相机投影与可连接路径；可另加 `--candidates` 使用扩充后的候选池。选点使用一致的投影掩码计算预期增量，最终统计始终使用实际分割掩码。

保存结果可单独复核，包含整条路径、每张原生图片的 88 个角点、文件哈希及覆盖回放一致性：

```bash
/home/tang/Project/Stark/stark_sdk_py/.venv/bin/python \
  /home/tang/Project/Hand_Eye_Calibration/sim/Wrist_calibration/verify_head_camera_motion.py
```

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

旧轴向安装示意保留在 `artifacts/end_board_setup/`，照片修订版位于 `artifacts/end_board_photo_setup/`。该入口只展示安装布局；右手持板的头部相机轨迹见本文开头。下面的轨迹与覆盖率结果对应此前“腕部相机看固定大板”的硬件。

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
