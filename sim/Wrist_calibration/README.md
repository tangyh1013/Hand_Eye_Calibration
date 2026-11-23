# SW1 V2 双腕相机标定轨迹

当前方案保存在 `artifacts/calibration_motion/trajectory.json`，是 MuJoCo 运动学仿真轨迹。

本目录集中保存腕部相机标定仿真的脚本、配置、图片和报告。文中的相对路径均以本目录为起点。

真机轨迹转换与回放位于同级 `real/Wrist_calibration/`，入口是项目根目录下的 `real/Wrist_calibration/sim_to_real.py`，默认只做离线验证。使用方法见该目录的 README。

```text
sim/Wrist_calibration/
├── README.md                      # 方案与启动说明
├── view_calibration_setup.py      # 整机与双腕实时预览
├── wrist_camera_preview.py        # 腕部相机渲染
├── calibration_motion.py          # 轨迹读取与插值
├── verify_calibration_motion.py   # 轨迹与图像检查
├── artifacts/
│   ├── model_preview/             # 整机、pose2 和板位预览图
│   ├── calibration_setup/         # 固定场景及双腕图像
│   └── calibration_motion/        # 当前轨迹、108 张原图及验证报告
└── legacy/                        # 早期配置和规划图，保留备查
```

机器人基座和腰部固定在 SDK 的 pose2，腰部角度为 `[0.6, -0.7, 0, 0] rad`。Q12-800-60 标定板保持竖直，外形 800 × 600 mm，格长 60 mm，检测规格为 11 × 8 内角点。板面中心在 base_link 坐标系 `[1.80, 0.00, 0.82] m`，长边水平。

| 阶段 | 拍摄数 | 用途 | 含返回 pose2 的时长 |
| --- | ---: | --- | ---: |
| 左臂运动，右臂保持 pose2 | 54 | 48 张拟合，6 张独立验证 | 365.2 秒 |
| 右臂运动，左臂保持 pose2 | 54 | 48 张拟合，6 张独立验证 | 362.4 秒 |

合计 108 个拍摄停点、110 段运动，约 12 分 8 秒。停点之间采用五次平滑插值，起止速度和加速度为零。规划关节速度上限 0.35 rad/s，加速度上限 0.60 rad/s²，每个拍摄点静止 1 秒。该时间表是仿真规划值，尚未结合真机驱动的速度、加速度和稳定判据。

相机位置、观察角度和图像中的标定板位置共同变化。拍摄点覆盖图像中央、四边和四角，并包含不同滚转、俯仰、偏航及距离。相机光心至板中心的距离约 1.01–1.73 m。JSON 中每个拍摄点包含 14 个关节角、规划法兰坐标变换、名义光学坐标变换、图像路径和角点坐标。法兰使用 `arm_link7_l` / `arm_link7_r`，变换含义为把该法兰坐标转换到 base_link 坐标。

108 张仿真图片均检测到 88 个内角点。用于拟合的 48 张图像，其内角点凸包在 640 × 480 画面上的并集面积，左侧为 87.25%，右侧为 87.69%。这个数值是整组图像的累计覆盖率。**单张图像的标定板面积占比超过 85% 这一要求没有实现**。当前远距离和标称广角模型下，单张内角点凸包仅占画面的约 1.4%–4.4%。部分边缘停点会裁去标定板的外白边，内角点保持可检测。

覆盖图为 `artifacts/calibration_motion/trajectory_summary.png`，示例图为同目录下的 `left_capture_examples.png` 和 `right_capture_examples.png`。该目录中的 `captures/left` 和 `captures/right` 保存全部仿真原图，文件名是筛选编号，实际执行顺序及对应图片见 JSON 的 `segments[].capture`。

对回放采样了 14,590 个姿态，相邻采样关节角变化最大 0.015 rad。基座、腰部、标定板及非活动手臂均保持固定，没有发现新增网格穿透。模型初始已有 body_face 与左右 arm_link1、左右 arm_link5 与 arm_link7 共 4 处凸网格重叠，按初始深度加 0.5 mm 容差检查。碰撞检查包含手部几何，使用可视网格的凸包，支架外形为近似模型，结果不是连续碰撞证明或真机动力学验证。检查结果保存在 `artifacts/calibration_motion/validation_report.json`。

预览使用标称 HFOV/VFOV/DFOV 为 161°/129°/197° 的名义径向投影，镜头位置按模型估计，光学安装角尚未实测。相机画面按无手部遮挡条件渲染，整机窗口显示手部模型。真实输出如果经过出厂去畸变或裁剪，其有效内参和视场可能不同，当前覆盖率与图像不能视为真机结果。将真实输出的 K、畸变参数或矫正模型、光学安装方向接入后，需要重新检查这些停点的可见性和覆盖率。仿真图只验证规划，不用于替代真实相机标定照片。

启动实时预览

```bash
cd /home/tang/Project/Hand_Eye_Calibration/sim/Wrist_calibration
env -u MUJOCO_GL /home/tang/Project/Stark/stark_sdk_py/.venv/bin/python view_calibration_setup.py \
  --trajectory artifacts/calibration_motion/trajectory.json --speed 4 \
  --wrist-snapshots artifacts/calibration_motion/live_cameras
```

`--speed 4` 为 4 倍仿真播放速度，改为 `1` 使用规划时间。双腕窗口实时刷新，Space 暂停或继续，R 重播，S 保存当前双腕画面，Q 或 Esc 关闭。`--start-at 400` 可从轨迹第 400 秒开始预览，`--render 输出路径.png` 可保存该时刻整机和双腕图像后退出。当前脚本不连接机器人驱动。

运行 `/home/tang/Project/Stark/stark_sdk_py/.venv/bin/python verify_calibration_motion.py` 可重新检查本地轨迹、固定部件、模型接触、运动速度和所有已保存图像的角点，并更新检查报告。
