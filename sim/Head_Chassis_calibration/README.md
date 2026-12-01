# 前向四相机标定仿真

对齐本机 `eno-navigation-cpp` 的 front 方案：12 个底盘站位、96 个四轴腰部姿态，72 个拟合点与 24 个留出验证点。默认 `plan`、`view`、`capture` 命令已切换到此方案；历史 48 点函数保留用于旧数据回归。

不需要 `calibration-models-v1.tar.gz`。场景从已安装 `stark_sdk_py` 的 SW1 V2 URDF 和网格重建，四路标称安装位姿及固定 Mei 参数来自参考配置。相机角色为 `chassis_front_left/right`、`head_front_left/right`；底部安装参考系为 `chassis_base`，头部为 `body_face`。此模型不代表当前 SDK 已有实际前向底盘通道。

## 启动

查看整机运动、四路实时画面和累计投影覆盖率：

```bash
cd /home/tang/Project/Hand_Eye_Calibration
env -u MUJOCO_GL /home/tang/Project/Stark/stark_sdk_py/.venv/bin/python \
  -m sim.Head_Chassis_calibration.view --speed 2 --coverage
```

空格暂停，C 切换覆盖叠加，R 重播，Q 关闭。预览画面为 816×632；`--speed` 仅控制播放速度。实时覆盖是几何投影估计，离线覆盖由渲染图中的实际角点检测计算。

重建并检查全部图像：

```bash
MUJOCO_GL=egl OPENBLAS_NUM_THREADS=1 \
/home/tang/Project/Stark/stark_sdk_py/.venv/bin/python \
  -m sim.Head_Chassis_calibration.front_sim --validate
```

默认输出 `output/sim/Head_Chassis_calibration/front_joint_extrinsics/`，可用 `--output` 指定工程 output 下其他目录。只生成场景和几何检查可省略 `--validate`，或者运行 `python -m sim.Head_Chassis_calibration.plan`。原始输入保存在 `plans/Head_Chassis_calibration/front_joint_extrinsics/`，不依赖已删除的 output。

## 场景与轨迹

- Q12-800-60，800×600 mm、60 mm 格宽、12×9 格/11×8 内角点；**竖直放置**，下边缘着地，印刷面朝 -X。
- 板中心世界坐标 `[2.2,0.1,0.3] m`。第一站 `base_link` 为 `[0.4,-0.2,-12°]`。
- 全部站位：板法向距离 1.8/2.1 m，横向 -0.3/+0.3 m，偏航 -12/0/+12°。按参考 JSON 顺序执行。
- 四个腰轴均运动；双臂关节固定为 pose2，随躯干运动。末尾腰部回 pose2，底盘留在最后站。
- 腰部五次插值上限 0.15 rad/s、0.30 rad/s²，停留 2 s，在停留后第 1 s 的状态渲染图像。底盘预览是平滑的 xy/yaw 运动学路径，没有模拟车轮驱动；真机到站时间包含转向、驻车、反馈收敛。
- 每张原图 1632×1264，四路共 384 张。Mei 原图仅在检测环节映射到 2048×1264 虚拟针孔画布，焦距保持 816 px，原图保持不变。

板坐标原点在中心，X 沿行向右、Y 向上、正面为 +Z。内角点按行优先 `[(col-5)*.06, (3.5-row)*.06, 0]`。使用棋盘外角黑白色校正角点顺序；检测器不使用仿真真值来选择顺序。

## 输出与验证

`scene.mjb/xml`、`trajectory.json`、`nominal.json`、`images/`、`observations.json`、`geometry_validation.json`、`image_validation.json`、`overview.png`、`preview_000/047/095.png` 和 `coverage.png`。

已验证：96 个姿态、384 张图全部检测到 88 个角点；5827 个路径采样无检测到的碰撞，静态质心最小支撑边距约 160.6 mm，最小相邻角点间距约 11 px。CAD 外壳没有镜头孔，渲染只排除本相机的实心外壳与相机标记；碰撞检查排除机械铰接处相邻腰部壳体。

这些是运动学 CAD 筛查，不是实物干涉或动态稳定性证明。关节/平移路径采样步长至多 0.02 rad/m。SDK/真实支架、线缆与安装尺寸仍可能不同。

整机窗口和总览截图显式显示躯干、底盘外壳（MuJoCo 几何组 5、3）。这些组默认被 MuJoCo 隐藏，曾导致外壳缺失、手臂和轮子看似悬空；相机画面使用独立的可见性设置。

直接离线拟合及生成留出验证图：

```bash
OPENBLAS_NUM_THREADS=1 /home/tang/Project/Stark/stark_sdk_py/.venv/bin/python \
  -m Offline_calibration.head_chassis_extrinsics.report \
  --dataset /home/tang/Project/Hand_Eye_Calibration/output/sim/Head_Chassis_calibration/front_joint_extrinsics
```

本轮渲染图拟合的训练 RMS 为 0.1274 px，24 个留出姿态的验证 RMS 为 0.1286 px，雅可比数值秩 98/98。它验证算法和坐标一致性，不能当作真机标定精度。该方案面向外参可观测性，未追求内参标定的全画面覆盖。
