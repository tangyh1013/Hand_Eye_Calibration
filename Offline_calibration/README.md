# 腕部相机离线内参和手眼标定

算法输入为现有仿真 PNG、Q12-800-60 的 11×8 内角点及 60 mm 格长、每张图片对应的 `T_base_gripper_planned`。左右相机分别使用 48 张拟合图估计参数，保留各 6 张验证图；仿真相机位姿、预测角点、板的基座位姿不参与拟合，只在结果生成后用于评估。

实现步骤：从 PNG 重新检测角点 → 内参/畸变 → 每帧板到相机位姿 → 手眼 `T_gripper_camera` → 独立验证图重投影和固定板一致性检查。当前仿真使用鱼眼模型；真实出厂矫正图需使用与其输出一致的模型，仿真参数不能直接当作真机内参。

统一使用米和弧度；`T_A_B` 表示将 B 坐标转换到 A。光学坐标为 X 向右、Y 向下、Z 向前；腕部为 `arm_link7_l/r`。固定板关系为 `T_base_gripper @ T_gripper_camera @ T_camera_board = T_base_board`。左右腕相机相对位姿会随双臂动作变化，不输出一个恒定的双目外参。

## 运行

使用现有 SDK 的 Python 环境，无需启动 MuJoCo、DDS 或机器人：

```bash
/home/tang/Project/Stark/stark_sdk_py/.venv/bin/python \
  /home/tang/Project/Hand_Eye_Calibration/Offline_calibration/calibrate.py
```

默认读取 `output/sim/Wrist_calibration/artifacts/calibration_motion/trajectory.json` 和对应的原始 PNG，同时标定左右腕。输出自动写入工程根目录 `output/Offline_calibration/sim_<UTC时间>/`。指定目录必须尚不存在，避免覆盖既有结果：

```bash
/home/tang/Project/Stark/stark_sdk_py/.venv/bin/python \
  /home/tang/Project/Hand_Eye_Calibration/Offline_calibration/calibrate.py \
  --side both --model fisheye \
  --output /home/tang/Project/Hand_Eye_Calibration/output/Offline_calibration/new_run
```

`--side` 支持 `left/right/both`。`--plan` 可更换同格式仿真轨迹，`--image-root` 指定清单中相对图片路径的根目录；默认取轨迹文件的三级父目录，即 `output/sim/Wrist_calibration/`。`--model pinhole` 使用针孔模型加五参数 Brown 畸变；当前鱼眼仿真应使用默认 `fisheye`。真实矫正输出需先准备实际图片及与曝光对应的机器人位姿，本次 CLI 只接收仿真清单，不把真机 dry-run 的虚拟反馈当作实测数据。

## 算法和坐标

1. 校验图片 SHA256 和统一分辨率，使用 `findChessboardCornersSB` 从 PNG 重新检测全部角点；检测失败立即报错，不静默丢图。
2. 仅对 `use=fit` 的图像求内参。鱼眼模型采用 `theta_d = theta * (1 + k1*theta² + k2*theta⁴ + k3*theta⁶ + k4*theta⁸)`，估计 `fx/fy/cx/cy` 和四个畸变系数，固定 skew=0。针孔选项估计 `k1/k2/p1/p2/k3`。
3. 取得每帧 `T_camera_board`；鱼眼 PnP 先把检测角点转换成无畸变归一化光线，再在原始像素域优化位姿，避免把鱼眼畸变参数传入普通针孔 PnP。
4. 使用机器人和板位姿之间的相对运动构建 `AX=XB`，旋转对数加 SVD 求旋转，线性最小二乘求平移。拒绝静止或仅绕一根轴运动的退化数据。
5. 固定已估计的 K/D，只用拟合图联合优化 `T_gripper_camera` 和一个固定 `T_base_board`，采用原图像素残差和 `soft_l1` 损失。整个流程不读取名义相机安装值作为初值。
6. 所有参数固定后，才处理预留验证图。分别计算逐图 PnP 重投影误差、直接由 `T_base_gripper @ T_gripper_camera` 预测的像素误差，以及反算固定板位的漂移。

没有标记的矩形棋盘格，其坐标轴标签可能整体相差 180°。当前数据的检测顺序一致；若实际采集中逐帧翻转，固定板检查会失败，需要统一角点顺序或使用带方向标记的板。仿真报告同时保留原始轴标签误差和等价轴标签误差；这只影响板坐标命名，不改变相机到腕部的手眼变换。

质量门限固定在 `calibrate.py`：每张图 PnP RMS ≤1 px、机器人预测 RMS ≤2 px、板位平移漂移 ≤5 mm、旋转漂移 ≤1°。拟合和验证集合均检查；每侧要求 >30 张拟合图、至少 3 张验证图。仿真安装值对照另检查手眼平移 ≤2 mm、旋转 ≤0.5°。超限保存失败报告并返回非零退出码，不通过改变验证集或删除差图来达标。径向单调性只检查已观测角域，未观测区域不作精度保证。

## 输出

| 文件 | 内容 |
| --- | --- |
| `left_calibration.json` / `right_calibration.json` | K、D、模型、分辨率、双向手眼变换、估计板位、每帧位姿与误差 |
| `observations.json` | 实际检测角点、拟合/验证划分、图片哈希、机器人位姿、板点米制坐标 |
| `summary.json` | 通过状态、数据来源哈希、库版本、验证指标 |
| `simulation_comparison.json` | 拟合完成后与仿真安装真值及名义投影参数的比较 |
| `report.md` | 参数和误差说明 |
| `error_summary.png` | 左右相机逐图重投影及固定板漂移曲线 |
| `validation_overlay.png` | 两侧误差最大的验证图：检测角点与机器人预测角点叠加 |

使用结果时，相机中的三维点可通过 `p_base = T_base_gripper @ T_gripper_camera @ p_camera` 转入机器人基座。每帧 `T_base_camera` 随关节姿态变化；`T_gripper_camera` 才是固定安装外参。像素不能直接乘 4×4 位姿变换，须先结合深度和对应的 K/D 还原三维点。

## 本次仿真结果

完整结果在 `output/Offline_calibration/sim_validation/`，108 张图均检测到全部 88 个角点，质量检查通过。

| 指标 | 左腕 | 右腕 |
| --- | ---: | ---: |
| 拟合图片 / 验证图片 | 48 / 6 | 48 / 6 |
| 内参拟合 RMS | 0.1599 px | 0.1808 px |
| 独立验证 PnP RMS | 0.1526 px | 0.1585 px |
| 独立验证机器人预测 RMS | 0.1713 px | 0.1729 px |
| 手眼平移与仿真安装值之差 | 1.5681 mm | 0.9091 mm |
| 手眼旋转与仿真安装值之差 | 0.0395° | 0.0996° |

这些数值反映现有渲染图的角点量化、投影拟合与手眼求解误差；不是实际相机的标定结果。真实标定还取决于输出图像模型、实际板格尺寸、关节反馈和图像同步。

## 测试和依赖

```bash
/home/tang/Project/Stark/stark_sdk_py/.venv/bin/python -m unittest discover \
  -s /home/tang/Project/Hand_Eye_Calibration/Offline_calibration -p 'test_*.py'
```

数值测试覆盖两种投影模型的参数恢复、手眼变换方向、退化运动、非单调畸变、图片完整性和缺失相机。额外测试会破坏验证图对应的机器人位姿，确认拟合参数保持不变且验证失败；数据读取器不需要任何名义光学位姿或预测角点字段。

当前验证环境：Python 3.11、OpenCV 5.0.0、NumPy 2.3.5、SciPy 1.16.3；Matplotlib 用于离线绘图。鱼眼标定常量及角点数组布局兼容 OpenCV 4/5 的接口差异。运行全程不加载真机 SDK 控制模块。

## 头部相机：用实拍修正仿真

头部外参采用“先采集、后离线求解”：`../real/Head_calibration/head_extrinsic_capture.py` 保存原生双目图和曝光配对的实测 `T_body_face_r_wrist`，不要求内参、不执行任何标定求解。72 点轨迹中 60 点拟合、12 点独立验证。正式 K/D 的获取方式由用户后续提供，届时离线固定内参，分别求 `T_body_face_camera_left/right` 和共享的未知 `T_r_wrist_board`。外参参考系为 `body_face`，无需腰部电机记录；若要换算到移动底盘/世界系，需要另行获得对应变换。保存的数据格式、时间语义及目录见 `../real/Head_calibration/README.md`。目前未对这轮新数据运行最终外参标定，也不将下方对齐结果作为正式标定。

`head_sim_alignment.py` 是用于轨迹规划的模型对齐工具，输入为头部采集目录的实际角点和曝光时刻 `T_body_face_r_wrist`。它与上面的腕部离线标定入口分开，输出明确标记 `final_calibration=false`，不能当作已经完成的精密内外参标定。

实现联合优化右腕到标定板的固定变换、两路相机到 `body_face` 的固定变换以及各自的 `fx/fy/cx/cy/k1/k2`。只用 `use=fit` 的数据拟合，验证图片的机器人位姿保持实测值，不另行优化其板位来降低验证误差。安装初值来自现有仿真；拟合得到的是有效安装变换，也可能吸收关节零位或 URDF 偏差，不能据此认定机械支架实际偏转了相同角度。

2026-11-26 的 117 对实拍中，原整图检测成功 64 / 73 张。用初次拟合引导原生像素 ROI 重检后为 99 / 98 张，未补造缺失角点、未缩放或重写原图。拟合使用左 88、右 86 张，独立验证使用左 11、右 12 张；固定机器人位姿预测角点的验证 RMS 从约 28.35 / 29.21 px 降至 **1.52 / 2.05 px**。训练角点凸包的总体包络用于限定后续规划区域，验证图片不参与包络构建；这不是实际镜头的精确成像边界。

在有原始数据的 Thor 上可分两步复现；输出目录必须不存在：

```bash
# 第一次：使用原 coverage/detections.jsonl 中已检测的角点。
/home/eno/application_ws/stark_sdk_py/.venv/bin/python \
  /home/eno/application_ws/Hand_Eye_Calibration/Offline_calibration/head_sim_alignment.py \
  --dataset /绝对路径/head_right_real_运行目录 \
  --output /绝对路径/alignment_initial

# 第二次：对原来漏检的图片进行原生像素 ROI 重检，再重新拟合。
/home/eno/application_ws/stark_sdk_py/.venv/bin/python \
  /home/eno/application_ws/Hand_Eye_Calibration/Offline_calibration/head_sim_alignment.py \
  --dataset /绝对路径/head_right_real_运行目录 \
  --recover-using /绝对路径/alignment_initial/profile.json \
  --output /绝对路径/alignment_recovered
```

这些是代码同步后的复现命令；本次修改未部署到远端控制入口。原始数据留在 Thor，本地已有的派生角点证据也可直接传入 `--observations /绝对路径/observations_recovered.json`，无需原图。输出 `profile.json`、`fit_report.json`、`observations.json` 均保存数据来源或文件指纹。当前规划采用的固定副本位于 `../sim/Head_calibration/profiles/head_real_20261126.json`。

实现与接口依据：[OpenCV 鱼眼模型](https://docs.opencv.org/4.x/db/d58/group__calib3d__fisheye.html)、[OpenCV 手眼标定坐标约定](https://docs.opencv.org/4.x/d9/d0c/group__calib3d.html)、[OpenCV 5 标定接口](https://github.com/opencv/opencv/blob/5.x/modules/calib/include/opencv2/calib.hpp)。


## 腕部外参单独采集的新数据

`real/Wrist_calibration/wrist_extrinsic_capture.py` 现在采集 **1632×1264** 的腕部原生图，每侧 40 张 fit + 8 张 validation，配套 `samples.jsonl` 和 `dataset_manifest.json`。此流程只采集；正式 K/D 将由用户后续提供，不在机器人运行中估计内参或外参。

新数据的机器人变换是实测双臂反馈计算的 `T_body_face_gripper`，末端为 `arm_link7_l/r`；静止板 Q12-800-60 的坐标以首内角点为原点、格距 0.06 m，板位也作为未知量。离线应固定与图像流匹配的正式 K/D，解 `T_body_face_gripper_i @ T_gripper_camera @ T_camera_board_i = T_body_face_board`，仅 fit 数据参与估计，validation 保留独立验证。

WebRTC 发送端曝光时钟尚未验证；默认反馈配对使用接收时间代理。每张图保留原始发送时间、接收时间和停点附近完整的双臂反馈，先做时钟/稳定性审查及棋盘格方向一致化，再进入正式外参求解。图像是 WebRTC 解码后的原生 PNG，不在应用层缩放或去畸变。

现有 `calibrate.py` 仍是上文的仿真联合内外参 CLI，**不直接读取这一真机数据格式，也不会在采集结束后自动运行**。正式内参输入协议确定后，再接入真机外参离线入口。
