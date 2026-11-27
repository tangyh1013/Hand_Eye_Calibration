# SW1 V2 头部相机标定仿真

运行产物统一保存在工程根目录的 `output/sim/Head_calibration/artifacts/`，不写入 `sim/Head_calibration/`。以下输出路径均相对工程根目录；终端会打印实际绝对路径。

## 当前：只采集头部外参数据，内参后续提供

默认预览已切换到 `output/sim/Head_calibration/artifacts/head_extrinsic_right_20261126/trajectory.json`：**60 个拟合点 + 12 个独立验证点**，左右各 72 张原生仿真图。内参暂不参与求解；现有实拍拟合参数仅用于选点和可见性预测。拍完真机数据后再提供正式 K/D，并单独运行离线外参标定。

选点优先考虑腕部 SE(3) 姿态差异，包括板面内转动、不同轴倾斜和位置变化；累计图像覆盖只作诊断。两路均要求完整的 88 个角点，最小间距 10 px、斜视角 ≤45°、角点位于各边留出 15% 余量的区域内，并距实拍角点总体包络至少 64 px。规划板距为 0.20–0.40 m，本次实际停点距离约 0.20–0.35 m。

右臂 J6 上限继续为 +22°；左臂、腰部、头部固定在 pose2。共 **2,712 个路径采样通过**，仿真原速约 **7 分 9 秒**。全部 **144 张图均通过 88 角点复核**。拟合腕部位置在 `body_face` 三轴上的跨度约 19.6 / 48.2 / 39.9 cm，最大两姿态相对旋转约 155.4°；多轴变化检查通过。这些是几何指标，不是外参精度保证。

```bash
env -u MUJOCO_GL /home/tang/Project/Stark/stark_sdk_py/.venv/bin/python \
  /home/tang/Project/Hand_Eye_Calibration/sim/Head_calibration/view_head_camera_motion.py \
  --speed 2
```

窗口显示左右相机与累计覆盖；空格暂停，R 重新播放，C 切换角点/板面覆盖。新目录保存 `live_coverage_preview.png`、`extrinsic_pose_diversity.png`、`replay_verification.json`、`report.md`、每个停点的双目原生图及 JSON 位姿。覆盖仅累计拟合点；本次角点凸包并集为左 23.86%、右 24.89%，包含白边的板面并集为 44.61%、45.58%。外参选点没有追求 85% 全画幅覆盖。

重新生成需指定尚不存在的输出目录，候选提案复用下方已对齐规划的缓存，每个入选点重新检查几何、图像与路径：

```bash
MUJOCO_GL=egl __EGL_VENDOR_LIBRARY_FILENAMES=/usr/share/glvnd/egl_vendor.d/10_nvidia.json \
OPENBLAS_NUM_THREADS=1 /home/tang/Project/Stark/stark_sdk_py/.venv/bin/python \
  /home/tang/Project/Hand_Eye_Calibration/sim/Head_calibration/plan_head_extrinsic_motion.py \
  --output /home/tang/Project/Hand_Eye_Calibration/output/sim/Head_calibration/artifacts/head_extrinsic_rebuild
```

对应采集入口是 `../../real/Head_calibration/head_extrinsic_capture.py`，启动双臂回 pose2 后仅右臂走轨迹，连续稳定 1 秒后各取一张原生图，每点保留 2 秒稳定停留。采集和离线外参计算分开，本次未运行真机或同步远端。

## 覆盖优先的对齐仿真：264 点

`view_head_camera_motion.py` 可显式打开 `output/sim/Head_calibration/artifacts/head_right_real_aligned_20261126/trajectory.json`。实时窗口同时显示双目图像和各自累计角点覆盖，C 键可切换含白边板面覆盖。热图统计使用完整的 **1632×1264** 像素；移动过程和验证图片不计入拟合覆盖。

```bash
env -u MUJOCO_GL /home/tang/Project/Stark/stark_sdk_py/.venv/bin/python \
  /home/tang/Project/Hand_Eye_Calibration/sim/Head_calibration/view_head_camera_motion.py \
  --trajectory /home/tang/Project/Hand_Eye_Calibration/output/sim/Head_calibration/artifacts/head_right_real_aligned_20261126/trajectory.json \
  --speed 4
```

旧模型只依据标称 FOV 和照片估计板位。现在用真机曝光时记录的右腕位姿与检测角点，联合拟合两路成像参数及板的有效安装变换。预留验证图片的角点预测 RMS 为左 **1.52 px**、右 **2.05 px**。参数位于 `profiles/head_real_20261126.json`，属于暂定的规划模型，并非最终内外参标定结果。拟合工具及复现方式见 `../../Offline_calibration/README.md` 的头部对齐部分。

新规划要求至少 **240 个拟合点 + 24 个验证点**；有新增覆盖收益时可继续增加至 360 个拟合点。候选点优化的是内角点凸包覆盖与姿态变化，板面白边不参与这个覆盖目标。每个采集点保留 2 秒停留。仍只运动右臂，左臂、腰部和头部固定；J6 ≤ +22°，原有其他关节范围、速度、加速度及碰撞检查保留。

本次实际选出 **240 拟合 + 24 验证，共 264 个停点、528 张仿真图片**。整幅有效角点覆盖预测为 **左 68.25%、右 69.38%**，双目合计为 **68.81%**（分母为两张完整图像的总像素数）。若只看实拍角点总体包络内部，则分别为 88.08%、88.27%；两种分母不能混用，整幅 85% 目标尚未达到。

仿真时长 **21 分 9 秒**。独立重载后验证了 6,927 个路径采样，528 张图片均检出并匹配 88 个角点，覆盖重播清零检查通过。左路第 136 张有强阴影，独立复核使用显式归一化/高精度原生 ROI 重检，误差 0.61 px；仍保留 2 px 上限。该重检记录在 `replay_verification.json` 中。

- 角点距实拍训练角点总体包络至少 24 px，相邻角点间距至少 8 px，入射角不超过 55°。图像灰色区域表示未由现有实拍支持的规划区域，**不代表真实传感器边界或精确镜头遮挡**。
- 相机 CAD 外壳未开透明镜头孔。新光心根据实拍拟合，光学渲染和可见性射线略过该未开孔外壳；整机视图和碰撞检测仍保留外壳。RGB 保留抗锯齿，分割 ID 使用独立无多重采样缓冲，避免 GPU 将物体 ID 混色。
- 原 117 对图经原生 ROI 重检后，左 99 / 右 98 张成功检出。只统计拟合图片时，实拍角点覆盖为 **43.89% / 42.77%**；旧仿真同口径预测为 **48.73% / 47.01%**。此前约 88% 是含白边板面覆盖，不能当作有效角点覆盖。
- 完整新结果及前后对比见新产物目录的 `report.md`、`validation_report.json`、`coverage_comparison.png` 和 `replay_verification.json`。仿真预测覆盖必须经下一轮实拍复核，点数增加不能保证相机所有像素均可被右臂覆盖。

264 点版本明确标记为 `simulation_only`，real 入口仍拒绝直接执行它。上方 72 点外参专用版本具有额外的任务标记、质量约束和多轴变化复核，可由对应 real 入口重建场景、检查模型及完整路径后转换。远端原 117 点控制轨迹尚未被替换。

重新生成（输出必须为新目录，中断恢复加 `--resume`）：

```bash
MUJOCO_GL=egl OPENBLAS_NUM_THREADS=1 \
  /home/tang/Project/Stark/stark_sdk_py/.venv/bin/python \
  /home/tang/Project/Hand_Eye_Calibration/sim/Head_calibration/plan_aligned_head_motion.py \
  --fit-count 240 --max-fit-count 360 --validation-count 24 \
  --output /home/tang/Project/Hand_Eye_Calibration/output/sim/Head_calibration/artifacts/head_real_aligned_rebuild
```

本机若 EGL 自动选到软件渲染，可额外设置 `__EGL_VENDOR_LIBRARY_FILENAMES=/usr/share/glvnd/egl_vendor.d/10_nvidia.json` 使用已验证的 NVIDIA 渲染器。生成器复核 54,603 个候选后逐点渲染两路原生图片、检查全部 88 个角点，再连接和复核完整路径。有限候选搜索不保证全局最优。

## 旧名义模型轨迹：117 点，现有 real 使用版本

右臂 link6 对应 `arm_j6_r`。+22° 上限现已用于候选采样、缓存复核、局部细化、路径连接和最终复核；负向下限及其他关节约束沿用原规划设置。标定轨迹只运动右臂，左臂、腰部和头部固定在 pose2。对应 real 启动时先将双臂从实测姿态回到 pose2，再保持左臂、执行右臂轨迹；腰部电机不参与控制。

在受限范围内新增 44,048 个可行候选，合并并重新复核 109,424 个候选后，按双目覆盖增益与姿态多样性重新选点。结果为 **117 个拍照点：105 个拟合、12 个验证，每点 2 秒**。选点在估计的新增覆盖增益低于阈值后结束，有限候选搜索不保证全局最优。

| 指标 | 当前结果 |
| --- | --- |
| J6 正向规划上限 / 轨迹最大角 | +22° / +21.5692° |
| J6 轨迹范围 | −42.0079° 至 +21.5692° |
| 左 / 右累计板面覆盖 | **88.01% / 88.15%** |
| 左 / 右角点凸包覆盖 | 48.73% / 47.01% |
| 拍照点 / 原生双目图片 | 117 点 / 234 张，每张均检出 88 个角点 |
| 整条路径复核 | 3,800 个采样，包含手部与支架 |
| 仿真时长 / real 默认半速标称时长 | 10 分 41 秒 / 17 分 28 秒，real 另加启动与稳定等待 |

产物位于 `output/sim/Head_calibration/artifacts/head_right_motion_j6_22_replanned_20261126/`。其 `trajectory.json` 仍是真机入口的默认输入；`j6_angle_limit.png` 显示全程角度及 22° 上限，`live_coverage_preview.png` 为当时的实时覆盖面板截图，`replay_verification.json` 保存重新载入场景后的全量复核结果。

```bash
env -u MUJOCO_GL /home/tang/Project/Stark/stark_sdk_py/.venv/bin/python \
  /home/tang/Project/Hand_Eye_Calibration/sim/Head_calibration/view_head_camera_motion.py \
  --speed 4
```

生成新的副本（输出目录必须尚不存在）：

```bash
MUJOCO_GL=egl /home/tang/Project/Stark/stark_sdk_py/.venv/bin/python \
  /home/tang/Project/Hand_Eye_Calibration/sim/Head_calibration/plan_head_camera_motion.py \
  --candidates /home/tang/Project/Hand_Eye_Calibration/output/sim/Head_calibration/artifacts/head_right_j6_22_search_20261126/candidates_refined.npz \
  --fit-count 96 --max-fit-count 192 --validation-count 12 \
  --output /home/tang/Project/Hand_Eye_Calibration/output/sim/Head_calibration/artifacts/head_right_j6_22_rebuild
```

场景导出保留 body/camera 位姿的 17 位有效数字，导出后重新载入并复核路径，避免默认 XML 写出精度影响贴近 8 px 边界的点。此次修复的原始场景、轨迹清单及原因记录位于 `serialization_evidence/`；修复保留原关节目标和拍摄图像，继续采用 8 px 边界检查。对应 real 已完成 117 点离线回放，记录在 `../../output/real/Head_calibration/j6_22_replanned_final_verified/`。本次仅在本地生成和验证。

## 历史筛点版本：158 点，J6 正向留余量

2026-11-26 真机记录在第 058 点出现 J6 目标 +30.12°、实测约 +25.37° 且估算力矩持续约 16 Nm 的受限现象。物理原因尚待现场确认，当时使用 **+22° 临时规划上限**，保留 158 个拍照点（149 拟合、9 验证），每点 2 秒。所有连接重新检查，4,127 个路径采样通过；316 张原生分辨率图像均复核到 88 个内角点。最大 J6 目标为 +21.57°。

历史筛点文件位于 `output/sim/Head_calibration/artifacts/head_right_motion_j6_limited/`。左右累计板面覆盖率分别为 **86.81% / 86.39%**，角点凸包覆盖率为 **50.33% / 47.91%**。图像与模型假设相同的保留点复用原始图片及哈希；移动路径重新检查，未放宽碰撞或关节约束。原始 172 点版本保留供对照，真机入口会拒绝该宽范围版本。

```bash
# 显式查看历史 158 点筛点版本
env -u MUJOCO_GL /home/tang/Project/Stark/stark_sdk_py/.venv/bin/python \
  /home/tang/Project/Hand_Eye_Calibration/sim/Head_calibration/view_head_camera_motion.py \
  --trajectory /home/tang/Project/Hand_Eye_Calibration/output/sim/Head_calibration/artifacts/head_right_motion_j6_limited/trajectory.json \
  --speed 4
```

该历史版本半速约 20 分 29 秒，另加启动及稳定等待；当前 real 默认入口使用上文的 117 点名义模型轨迹。生成过程在 `replan_head_camera_site_limits.py`，约束在 `head_camera_site_limits.py`；重新生成时 `--output` 必须指定新目录。此限制是基于实测停滞留出的规划余量，不能解释为已查明机械极限或已完成真机验证。

## 原始仿真轨迹：修正前，仅供对照

`view_head_camera_motion.py` 同时打开 MuJoCo 整机窗口和覆盖率窗口。后者上排为左右头部相机实时图像，下排为各自累计覆盖次数图：**灰 0 次、红 1 次、橙 2 次、黄 3 次、绿 ≥4 次**。每个拟合拍摄停点结束后才累加一次；移动过程、验证图片和另一只相机均不混入统计。暂停不会重复计数，重播会清零并按新进度累积。

```bash
env -u MUJOCO_GL /home/tang/Project/Stark/stark_sdk_py/.venv/bin/python \
  /home/tang/Project/Hand_Eye_Calibration/sim/Head_calibration/view_head_camera_motion.py \
  --trajectory /home/tang/Project/Hand_Eye_Calibration/output/sim/Head_calibration/artifacts/head_right_motion/trajectory.json \
  --speed 4
```

`--speed 4` 为四倍速预览，默认 `--speed 1`。**Space 暂停/继续，R 重播，C 切换板面/角点凸包热图，S 保存当前面板，Q 退出**。可用 `--start-at 秒数 --paused` 在指定时刻查看，`--coverage-layer corners` 默认显示角点凸包；加 `--snapshot /绝对路径/preview.png` 可无窗口保存面板（无显示环境需设置 `MUJOCO_GL=egl`）。

该原始版本生成 **160 个拟合停点 + 12 个验证停点**，每路 172 张原生分辨率图像，轨迹共 **774.57 s（约 12 分 55 秒）**。保存场景重新载入后复核了 4,681 个路径采样；全部 344 张图像均检出并匹配 88 个内角点。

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

产物位于 `output/sim/Head_calibration/artifacts/head_right_motion/`：`trajectory.json`、`scene.xml`、`captures/{left,right}/`、`masks/{left,right}/`、`coverage_dashboard.png`、`coverage_counts_{left,right}.npy`、`corner_coverage_counts_{left,right}.npy`、`validation_report.json` 和 `report.md`。`live_coverage_preview.png` / `live_corner_coverage_preview.png` 是完成拟合采集后的两种面板截图。实时面板校验掩码哈希，确保播放统计对应已验证的图片。

本节的 172 点、1.5 秒停留轨迹仅供历史对照。当前真机入口 `../../real/Head_calibration/head_camera_sim_to_real.py` 默认采用上文的 117 点重新选点轨迹，每点连续稳定 2 秒；详见 `../../real/Head_calibration/README.md`。

从候选缓存重新生成（输出必须是新目录）：

```bash
MUJOCO_GL=egl /home/tang/Project/Stark/stark_sdk_py/.venv/bin/python \
  /home/tang/Project/Hand_Eye_Calibration/sim/Head_calibration/plan_head_camera_motion.py \
  --candidates /home/tang/Project/Hand_Eye_Calibration/output/sim/Head_calibration/artifacts/head_right_motion/candidates.npz \
  --output /home/tang/Project/Hand_Eye_Calibration/output/sim/Head_calibration/artifacts/head_right_rebuild
```

不使用缓存时，可指定 `--sample-power 22` 搜索 4,194,304 组关节姿态。缓存载入也会按当前几何重新验证。当前候选池还在首批 89 个有效停点附近，以 0.025/0.06/0.12/0.24 rad 的高斯扰动搜索 131,072 次，补充全局采样遗漏的边缘姿态；实现为 `refine_head_camera_candidates.py`，总搜索次数为 4,325,376。

生成过程逐组保存原图、掩码及 `captures/NNN.json`，中断后可用同一输出目录加 `--resume` 继续。恢复会验证图片/掩码哈希、原生像素角点、当前板位/相机投影与可连接路径；可另加 `--candidates` 使用扩充后的候选池。选点使用一致的投影掩码计算预期增量，最终统计始终使用实际分割掩码。

保存结果可单独复核，包含整条路径、每张原生图片的 88 个角点、文件哈希及覆盖回放一致性：

```bash
/home/tang/Project/Stark/stark_sdk_py/.venv/bin/python \
  /home/tang/Project/Hand_Eye_Calibration/sim/Head_calibration/verify_head_camera_motion.py
```

## 当前硬件：按实物照片安装掌侧小标定板

此安装展示入口保留照片估计的初始几何；最新实拍拟合的有效安装变换用于本文顶部的轨迹场景，通过 `view_head_camera_motion.py` 查看。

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
  /home/tang/Project/Hand_Eye_Calibration/sim/Head_calibration/view_end_board_setup.py
```

`--view left_mount`、`--view right_mount` 或 `--view mount_side` 可以直接打开近景。鼠标可旋转和缩放；关闭窗口退出。

保存整机、左右末端、安装侧视四张图，以及可重复载入的场景 XML 和尺寸/变换 JSON：

```bash
MUJOCO_GL=egl /home/tang/Project/Stark/stark_sdk_py/.venv/bin/python \
  /home/tang/Project/Hand_Eye_Calibration/sim/Head_calibration/view_end_board_setup.py \
  --render-dir /home/tang/Project/Hand_Eye_Calibration/output/sim/Head_calibration/artifacts/end_board_photo_setup
```

旧轴向安装示意保留在 `output/sim/Head_calibration/artifacts/end_board_setup/`，照片修订版位于 `output/sim/Head_calibration/artifacts/end_board_photo_setup/`。该入口只展示安装布局；右手持板的头部相机轨迹见本文开头。下面的轨迹与覆盖率结果对应此前“腕部相机看固定大板”的硬件。


机器人 pose2 构造和鱼眼 cubemap 坐标共用 `../common/`，头部流程不依赖腕部标定模块。

2026-11-26 本地目录迁移已核对两套场景 XML 完全一致。当前及原始头部轨迹仅更新源文件路径、依赖指纹和派生来源链接，关节目标、时序、图片、掩码及场景均保持原样；迁移前清单和核对记录保存在 `output/sim/Head_calibration/artifacts/layout_migration_20261126/`。历史真机运行快照不改写。
