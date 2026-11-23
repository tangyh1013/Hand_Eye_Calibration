# SW1 V2 双腕相机标定仿真

当前轨迹是 `artifacts/calibration_motion/trajectory.json`，几何版本为 `board_facing_v2`。真机代码在项目根目录下的 `real/Wrist_calibration/`，默认只做离线验证。

## 这次修正

旧规划按超广角图像累计覆盖面积选点，没有限制镜头朝向。在旧轨迹第 91 秒，左相机光轴朝下约 62°，板中心偏离光轴约 72°；名义 161°/129°/197° 视场仍能在图像边缘画出板。这不能作为合理的朝板标定动作。旧的 108 个停点中，81 个停点的板中心偏角超过 45°。

检查 SDK 网格后，镜头前端确实沿相机外壳 `−Z`。这次保留该固定安装关系，通过手臂关节重新规划朝向；相机不会单独旋转、自动追踪板或根据板位置修改外参。整机预览增加了蓝色光轴，方向直接来自腕部相机的固定变换。双腕窗口显示实时偏角和仰角。相机图像隐藏手部和光轴辅助线，整机窗口仍显示手部。

仿真与真机离线检查共同使用 `camera_geometry.py`：

- 两个相机在全部采样运动段和停点处，板中心偏离光轴不超过 25°。
- 光轴仰角为 −15° 至 +30°，图像滚转不超过 ±30°。
- 拍摄候选点在上述角度边界内额外保留 3° 余量。
- 外板轮廓须在画面内，检查板的可见性、关节限位及模型接触。

旧轨迹、图片和报告保存在 `artifacts/calibration_motion_superseded_20261123/`，已标记失效。仿真回放和真机入口拒绝缺少新几何版本的旧轨迹；真机离线转换还会从 URDF 与关节角重新计算整段路径的相机朝向。

## 场景和新轨迹

基座、腰部和板固定。腰部采用 SDK pose2 `[0.6, -0.7, 0, 0] rad`，双臂从零位开始。Q12-800-60 外形 800 × 600 mm，格长 60 mm，检测规格为 11 × 8 内角点。板中心仍在 base_link 的 `[1.80, 0.00, 0.82] m`，长边水平、板面竖直。

| 项目 | 左臂 | 右臂 |
| --- | ---: | ---: |
| 拍摄停点 | 54（48 拟合 + 6 验证） | 54（48 拟合 + 6 验证） |
| 含归位的规划时间 | 347.92 秒 | 342.05 秒 |
| 停点最大板中心偏角 | 21.92° | 21.90° |
| 全路径采样最大偏角 | 24.61° | 24.75° |
| 相机至板中心距离 | 1.03–1.51 m | 1.04–1.54 m |
| 拟合图内角点凸包累计覆盖 | 15.26% | 15.58% |

合计 108 个拍摄停点、110 段运动，规划时间约 11 分 30 秒。先左臂运动并归位，再右臂运动并归位；非活动手臂保持 pose2。五次平滑插值的起止速度、加速度为零；速度上限 0.35 rad/s，加速度上限 0.60 rad/s²，拍摄停留 1 秒。真机默认半速加初始对齐约 21 分 14 秒，另计启动和实际稳定等待。

对整段回放重新检查了 13,636 个姿态，相邻采样关节变化最大约 0.015 rad。所有采样都满足板朝向、完整外框可见、固定部件不动以及接触限制。108 张重新渲染的图片均检出 88 个角点，检测坐标与该关节姿态的相机投影一致。报告为 `artifacts/calibration_motion/validation_report.json`。

碰撞检查包含手部，使用可视网格凸包。初始模型已有 body_face/arm_link1 和 arm_link5/arm_link7 的左右共 4 处重叠，仍允许初始深度增加最多 0.5 mm；结果不是连续碰撞证明或真机间隙验证。

**85% 图像占比要求仍未实现。** 新轨迹的单张内角点凸包面积约为画面的 1.5%–3.2%，整组累计覆盖约 15%，原来的 87% 已作废。不能为了提高覆盖率重新允许镜头朝下。相机到板较远且使用名义超广角模型时，板在图像中本来就小；需要实际输出内参、有效视场，再确定内参采集的板距和边缘覆盖方案。

当前镜头位置、传感器滚转和光学安装仍是模型估计，真实矫正输出的 K、畸变和裁剪未接入。名义径向模型不代表已经复现出厂矫正图像。仿真图不用于替代真实标定照片。

## 文件和运行

| 文件 | 用途 |
| --- | --- |
| `camera_geometry.py` | 固定安装、几何版本、朝板约束 |
| `plan_calibration_motion.py` | 可复现的关节采样、路径检查、108 张渲染及轨迹导出 |
| `view_calibration_setup.py` | 整机和双腕实时预览，蓝色光轴 |
| `wrist_camera_preview.py` | 刚性相机、名义投影、实时角度显示 |
| `calibration_motion.py` | 轨迹身份检查与五次插值 |
| `verify_calibration_motion.py` | 全路径、可见性、碰撞、图像与投影复核 |
| `test_camera_geometry.py` | 相机刚性关系及旧朝下姿态回归测试 |

```bash
cd /home/tang/Project/Hand_Eye_Calibration/sim/Wrist_calibration

# 整机与双腕实时预览；Space 暂停/继续，R 重播，S 保存，Q 关闭
# --start-at 123.15189832214466 --paused 可停在左臂第 19 个停点
env -u MUJOCO_GL /home/tang/Project/Stark/stark_sdk_py/.venv/bin/python \
  view_calibration_setup.py --trajectory artifacts/calibration_motion/trajectory.json --speed 1

# 复核当前结果，不连接硬件
/home/tang/Project/Stark/stark_sdk_py/.venv/bin/python verify_calibration_motion.py

# 在新目录中重新生成，不覆盖当前轨迹
MUJOCO_GL=egl /home/tang/Project/Stark/stark_sdk_py/.venv/bin/python \
  plan_calibration_motion.py --output artifacts/board_facing_rebuild
/home/tang/Project/Stark/stark_sdk_py/.venv/bin/python \
  verify_calibration_motion.py --plan artifacts/board_facing_rebuild/trajectory.json
```

第 19 个停点的整机图为 `artifacts/calibration_motion/corrected_left_019_overview.png`，对应双腕图为 `corrected_left_019_cameras/both_wrists_sim.png`。`--render 输出路径.png` 保存当前整机和双腕图后退出。全部标定原图在 `captures/left/` 和 `captures/right/` 中。
