# 前向四相机联合外参：离线求解与验证

从 `eno-navigation-cpp/camera_calibration` 提取纯几何、棋盘检测和求解逻辑。源提交与各文件 SHA256 保存在 `provenance.json`。已去除导航运行库、定位服务、设备控制、冻结仿真模型依赖，输入为采集目录的 `nominal.json` 和 `observations.json`。本模块不会连接机器人。

固定内参，只优化四个相机安装变换（24 个参数）、腰部 q2/q3 零偏（2 个）、12 个站位各自的 `T_chassis_base_board`（72 个），共 98 个参数。q1/q4 零偏固定为零。底盘里程计不作为外参真值。72 个姿态拟合、24 个留出验证；验证图不再独立拟合板位。

## 运行

```bash
cd /home/tang/Project/Hand_Eye_Calibration
OPENBLAS_NUM_THREADS=1 /home/tang/Project/Stark/stark_sdk_py/.venv/bin/python \
  -m Offline_calibration.head_chassis_extrinsics.report \
  --dataset /home/tang/Project/Hand_Eye_Calibration/output/real/Head_Chassis_calibration/<本次采集目录>
```

默认结果写到数据目录中的 `fit_<UTC时间>/`，也可用 `--output` 指定工程 output 下的新目录，不覆盖已有求解结果。对已有结果只生成验证图：加 `--verify-only --output <已有fit目录>`。

| 结果 | 内容 |
| --- | --- |
| `calibration.json` | 四相机固定安装外参、腰零偏、每站板位、训练/留出误差、数值秩及边界命中 |
| `fit_summary.json` | 初始化、优化与基线误差 |
| `static_mounts.json` | `chassis_base→底部光学系`、`body_face→头部光学系` 的固定变换 |
| `verification.json` | 留出验证、各图误差、数值检查、仿真/实拍标记 |
| `validation_overlay.png` | 四路留出图：绿圈为检测角点，红十字为固定外参及实测腰角的投影 |
| `validation_<camera>.png` | 单路完整验证图 |
| 数据目录 `coverage.png/json` | 全部检测帧内角点凸包在原生画面中的累计覆盖 |

长度 m，角度 rad；`parent_from_child` 将子系点变换到父系。相机光学轴为 X 右、Y 下、Z 前。相机安装变换为常量，头部到底盘的变换还要组合每帧腰部运动学及估计零偏。

默认数值检查：优化收敛、验证 RMS<1 px、P95<2 px、满秩、无参数撞边界、全部角点为正深度。单靠低重投影误差并不能证明绝对外参精度；已保留几何条件、留出误差、内参来源与时间配对证据。仿真额外报告相对已知仿真安装位姿的恢复误差。

参考方案中的共享 Mei 参数状态为 `shared_intrinsics_assumed_by_user_20261127_same_camera_module`。结果原样记录此来源，不将其标记为四路实测正式内参。正式内参必须对应原生输出模式；若参数改变，应重做原图矫正/检测，不能把旧矫正像素配上新 K。

求解器和图像工具均不依赖 MuJoCo，也不需要完整导航工程或仿真模型压缩包。

## 腰部比例和头部投影修正

使用同一数据集的常规求解结果作为初值。候选模型保留名义 URDF 链，在原有参数上加入四轴比例和两路头部整流域投影修正。拟合仅使用原训练集，输出同时记录训练和留出重投影误差、数值秩与边界命中情况。

```bash
OPENBLAS_NUM_THREADS=1 python -m Offline_calibration.head_chassis_extrinsics.waist_optics \
  --dataset "$DATASET" \
  --initial-fit "$FIT_DIR/calibration.json" \
  --output "$RESULT_DIR/scale_plus_head_optics.json"
```

头部修正系数作用于整流域投影。外参、关节修正和投影公式共同定义该候选模型。留出姿态来自同一批采集。
