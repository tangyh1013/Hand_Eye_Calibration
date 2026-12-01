# 头部与底部相机联合外参：固定底盘、腰部运动仿真

大板采用 Q12-800-60：外尺寸 800×600 mm，12×9 个方格，11×8 个内角点，格宽 60 mm。
板下边缘着地，印刷面朝向机器人，板面与地面夹角 80°，即向后倾斜 10°。
默认印刷面下边缘位于 `base_link` 前方 X=1.25 m，板中心 Y=0；板中心约为
`[1.3021, 0, 0.2975] m`。地面为 Z=0，背板下边缘接触地面。

## 固定和运动部分

- 底盘、车轮、`waist_joint1=0.6 rad`、`waist_link1` 及其底部双目固定。
- 仅运动 `waist_joint2`、`waist_joint3`、`body_face_joint`。
- 双臂关节保持 pose2，相对躯干固定，随躯干整体运动；保留手和小板支架作为遮挡物。
- 每段从静止开始、静止结束，使用五次插值；速度上限 0.15 rad/s，加速度上限 0.30 rad/s²。
- 默认 48 个停点，40 个 fit、8 个 validation。每点停留 2 s，到达后 1 s 保存四路同状态图像。
- 约 182.4 s，结束后返回 pose2。这里是运动学回放，没有物理驱动或硬件控制接口。

`waist_joint1` 固定是必要条件：当前 URDF 的底部相机安装在 `waist_link1` 上。
MuJoCo 的三个 `qpos` 是相对 pose2 的增量，导出的 `waist_position_rad` 和轨迹关节值是绝对关节角。

## 本机启动

先进入项目根目录：

```bash
cd /home/tang/Project/Hand_Eye_Calibration
```

查看整机运动、四路实时相机和拍摄覆盖统计：

```bash
env -u MUJOCO_GL /home/tang/Project/Stark/stark_sdk_py/.venv/bin/python \
  -m sim.Head_Chassis_calibration.view --speed 1.0
```

空格暂停，`R` 从头播放，`C` 切换累计角点覆盖叠加，`S` 保存当前面板，`Q` 关闭。
可以加 `--paused` 从静止开始查看。预览为 816×632，保存的原始采集图为 1632×1264。

重建轨迹（例如调整板的距离或倾角）：

```bash
/home/tang/Project/Stark/stark_sdk_py/.venv/bin/python \
  -m sim.Head_Chassis_calibration.plan --board-edge-x 1.25 --board-angle 80 --stops 48
```

重新保存全部原始图像并逐张验证大板角点：

```bash
MUJOCO_GL=egl \
__EGL_VENDOR_LIBRARY_FILENAMES=/usr/share/glvnd/egl_vendor.d/10_nvidia.json \
OPENBLAS_NUM_THREADS=1 \
/home/tang/Project/Stark/stark_sdk_py/.venv/bin/python \
  -m sim.Head_Chassis_calibration.capture
```

默认输出：`output/sim/Head_Chassis_calibration/waist_joint_extrinsics/`。
如需保留不同方案，为 `plan` 指定不同的 `--output`，并给 `capture`、`view` 指定相应 `--plan .../trajectory.json`。
删除 output 后应先重建轨迹，再启动查看或采图。

## 数据和坐标约定

- `trajectory.json`：完整轨迹、绝对关节角、停留/拍摄时刻、板规格、四路内参、模型来源和检查结果。
- `scene.mjb`：规划所用的精确二进制场景，包含模型资源。使用生成它的 MuJoCo 版本，目前是 3.3.7。
- `scene.xml`：便于阅读的场景副本。XML 序列化会舍入数值，因此采集和回放加载 `scene.mjb`。
- `images/{head_forward_left,head_forward_right,chassis_left,chassis_right}/000.png` 等：四路原始彩色图，192 张。
- `frames.jsonl`：每个停点一条，含四张图路径与 SHA256、同一仿真时刻、腰部四关节角、固定双臂角、各坐标变换和图像角点检测结果。
- `validation_summary.json`：192 张图是否全部检测/匹配、像素误差、底部位姿变化、视距、姿态变化和覆盖率。
- `four_cameras_*.png`、`overview_*.png`：四路面板及对应整机图。
- `coverage.png`：48 次拍摄的内角点凸包并集；绿色为累计区域，黄色为 validation 帧轮廓。它不是棋盘外框面积。

所有长度单位为 m，关节角为 rad，图像大小按 `[宽, 高]`。`T_A_B` 把 B 系坐标变换到 A 系。
本场景 `base_link` 与世界系重合。相机采用光学坐标：X 向图像右、Y 向下、Z 向前。
板坐标原点在印刷面中心，X 沿横向，Y 沿板面向下，印刷面朝向 -Z。
88 个内角点按行优先排列：`[(col*0.06-0.30, row*0.06-0.21, 0)]`，row=0..7、col=0..10。

`frames.jsonl` 中 `T_base_body_face`、`T_base_waist_link1` 可用于运动学约束；
`T_base_camera`、`T_camera_board` 为仿真真值，供验证用。角点检测仅在大板附近 ROI 内进行，
用仿真真值消除棋盘角点顺序歧义，并检查 RMS<1 px、最大误差<3 px，防止误识别手上的小板。

## 联合标定时如何使用

头部随腰部运动，头部与底部相机之间的变换随关节角变化。
应标定固定安装外参 `T_body_face_head_camera` 与 `T_waist_link1_chassis_camera`，
再用每帧腰部位置计算两相机之间的变换。不能把整段数据当作刚性双目直接求一个恒定的头部到底部变换。

同一大板的约束可写成：

```text
T_base_body_face(i) * T_body_face_head * T_head_board(i)
  = T_base_waist_link1 * T_waist_link1_bottom * T_bottom_board(i)
  = T_base_board  （固定）
```

底部和板都固定，因此底部图像的板位置不会扩大覆盖；不同腰姿主要为头部安装外参提供多轴观测。
底部同一板姿的重复观测不能单独检验其全视场准确性。正式标定仍需真实相机内参、实拍图、同步实测腰部角和可靠的腰部运动学。

## 模型依据与验证范围

头部使用 2026-11-27 已读取的 EEPROM Mei `K/D/xi` 和该次离线标定的 `T_body_face_camera`，
来源记录固化在 `profiles/head_20261127.json`。按用户提供的“底部与头部同型号”，底部暂借头部对应左右眼的 `K/D/xi`；
底部安装位姿采用 URDF 标称值，尚未读取底部独立 EEPROM 或测量其安装外参。

URDF 的实心 CAD 外壳没有镜头开孔。渲染和光线遮挡检查仅省略各相机自己的实心外壳以及相机标记，
保留手臂、手、支架和其他壳体；整机视图仍显示全部外壳。
几何碰撞使用 CAD 凸包，排除机械铰接处的相邻腰部壳体，保留非相邻碰撞检查。
路径按最大关节步长 0.025 rad 采样检查。质心检查使用 URDF 质量，附加小板支架未测质量，不能作为真机动态稳定性证明。

当前 48 点结果：192/192 张检测并匹配 88 角点；底部位姿变化为零；头部最小相邻角点间距约 15.5 px，底部约 24.0 px。
这些像素误差衡量渲染图与仿真真值的一致性，不代表真实外参标定精度。

实现依据：[MuJoCo 场景保存](https://mujoco.readthedocs.io/en/3.3.7/modeling.html#saving-models)、
[MuJoCo 相邻接触排除](https://mujoco.readthedocs.io/en/3.3.7/XMLreference.html#contact-exclude)、
[OpenCV omnidir 投影实现](https://github.com/opencv/opencv_contrib/blob/4.x/modules/ccalib/src/omnidir.cpp)。

回归检查：

```bash
/home/tang/Project/Stark/stark_sdk_py/.venv/bin/python -m unittest \
  sim.Head_Chassis_calibration.test_scene \
  sim.Head_Chassis_calibration.test_checks \
  sim.Head_Chassis_calibration.test_view
```
