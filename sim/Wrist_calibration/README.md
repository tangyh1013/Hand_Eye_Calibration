# SW1 V2 双腕相机标定仿真

当前轨迹是 `artifacts/calibration_motion/trajectory.json`，几何版本为 `board_facing_v2`。真机代码在项目根目录下的 `real/Wrist_calibration/`，默认只做离线验证。

## 光轴约束

旧规划按超广角图像累计覆盖面积选点，没有限制镜头朝向。在旧轨迹第 91 秒，左相机光轴朝下约 62°，板中心偏离光轴约 72°；名义 161°/129°/197° 视场仍能在图像边缘画出板。这不能作为合理的朝板标定动作。旧的 108 个停点中，81 个停点的板中心偏角超过 45°。

检查 SDK 网格后，镜头前端确实沿相机外壳 `−Z`。这次保留该固定安装关系，通过手臂关节重新规划朝向；相机不会单独旋转、自动追踪板或根据板位置修改外参。整机预览增加了蓝色光轴，方向直接来自腕部相机的固定变换。双腕窗口显示实时偏角和仰角。相机图像隐藏手部和光轴辅助线，整机窗口仍显示手部。

仿真与真机离线检查共同使用 `camera_geometry.py`：

- 两个相机在全部采样运动段和停点处，板中心偏离光轴不超过 25°。
- 光轴仰角为 −15° 至 +30°，图像滚转不超过 ±30°。
- 拍摄候选点在上述角度边界内额外保留 3° 余量。
- 外板轮廓须在画面内，检查板的可见性、关节限位及模型接触。

旧轨迹、图片和报告保存在 `artifacts/calibration_motion_superseded_20261123/`，已标记失效。仿真回放和真机入口拒绝缺少新几何版本的旧轨迹；真机离线转换还会从 URDF 与关节角重新计算整段路径的相机朝向。

## 场景和新轨迹

基座、腰部和板固定。腰部采用 SDK pose2 `[0.6, -0.7, 0, 0] rad`，双臂从零位开始。Q12-800-60 外形 800 × 600 mm，格长 60 mm，检测规格为 11 × 8 内角点。本次比较了 15 组固定板位，选用 base_link 的 `[1.00, 0.00, 0.82] m`：基座前方 1.00 m、左右居中、中心高度 0.82 m，长边水平、板面竖直。相较上一版，板沿 X 移近 0.80 m，支架和底脚同步移动。

| 项目 | 左臂 | 右臂 |
| --- | ---: | ---: |
| 拍摄停点 | 54（48 拟合 + 6 验证） | 54（48 拟合 + 6 验证） |
| 含归位的规划时间 | 217.86 秒 | 215.94 秒 |
| 停点最大板中心偏角 | 21.95° | 21.40° |
| 全路径采样最大偏角 | 22.92° | 21.79° |
| 相机至板中心距离 | 0.290–0.399 m | 0.280–0.393 m |
| 单张可见板面实际像素占比 | 30.02%–43.06% | 30.05%–44.22% |
| 拟合图内角点凸包累计覆盖 | 41.05% | 39.86% |

合计 108 个拍摄停点、110 段运动，规划时间约 7 分 14 秒。先左臂运动并归位，再右臂运动并归位；非活动手臂保持 pose2。五次平滑插值的起止速度、加速度为零；速度上限 0.35 rad/s，加速度上限 0.60 rad/s²，拍摄停留 1 秒。真机默认半速加初始对齐约 12 分 42 秒，另计启动和实际稳定等待。

对整段回放重新检查了 7,481 个姿态，相邻采样关节变化最大约 0.015 rad。所有采样都满足板朝向、完整外框可见、固定部件不动以及接触限制。额外使用各机器人网格包围盒对板面法向的投影，保证包含手部在内的机器人与整块板所在平面的保守间隙至少 20 mm。近处鱼眼投影的边缘会弯曲，完整入镜检查使用 128 个边界点，不只检查四个顶点。108 张重新渲染的图片均检出 88 个角点，检测坐标与该关节姿态的相机投影一致。报告为 `artifacts/calibration_motion/validation_report.json`。

碰撞检查包含手部，使用可视网格凸包。初始模型已有 body_face/arm_link1 和 arm_link5/arm_link7 的左右共 4 处重叠，仍允许初始深度增加最多 0.5 mm；结果不是连续碰撞证明或真机间隙验证。

**85% 图像占比要求仍未实现。** 当前 108 个停点每张实际板面像素占比至少 30%，最大 44.22%。这一指标来自 MuJoCo 的物体分割渲染，包含白边，排除背景和支架；没有用包围矩形、内角点凸包或裁剪/放大代替板面面积。保存的 `masks/left`、`masks/right` 与每张原图一一对应。

实时窗口顶部显示 `BOARD xx.x%` 和 `FULL BOARD` / `CLIPPED`，分母是各自完整的 640×480 相机画面；百分比每帧更新。`FULL BOARD` 指完整板的投影边界处于画面内，停点还会另行检查 88 个角点。双臂顺序拍摄，非活动手臂在 pose2 下约为 23.3%，不算拍摄停点。示例左腕第一停点为 43.1%，右腕第一停点为 44.2%。

按当前名义投影做的正对居中、无机器人遮挡对照：板距 16 cm 时面积约 67%且全板入镜；板距 8 cm 时面积约 87%，但外板和内角点都被裁切。这个对照不是全姿态可达性的数学上界，也不能用被裁切的图冒充完成 85% 标定要求。数据见 `artifacts/front_parallel_board_area.json`。板位搜索记录见 `artifacts/board_layout_search.json`。上一版 1.80 m 板位保存在 `artifacts/calibration_motion_far_20261123/`。

当前镜头位置、传感器滚转和光学安装仍是模型估计，真实矫正输出的 K、畸变和裁剪未接入。名义径向模型不代表已经复现出厂矫正图像。仿真图不用于替代真实标定照片。

## 文件和运行

| 文件 | 用途 |
| --- | --- |
| `search_board_layout.py` | 比较 15 组板位，检查 pose2 入口和可达性 |
| `camera_geometry.py` | 固定安装、几何版本、朝板约束 |
| `plan_calibration_motion.py` | 可复现的关节采样、路径检查、108 张渲染及轨迹导出 |
| `view_calibration_setup.py` | 整机和双腕实时预览，蓝色光轴 |
| `wrist_camera_preview.py` | 刚性相机、名义投影、分割面积、实时角度和占比显示 |
| `calibration_motion.py` | 轨迹身份检查与五次插值 |
| `verify_calibration_motion.py` | 全路径、可见性、碰撞、图像与投影复核 |
| `test_camera_geometry.py` | 相机刚性关系及旧朝下姿态回归测试 |

```bash
cd /home/tang/Project/Hand_Eye_Calibration/sim/Wrist_calibration

# 整机与双腕实时预览；Space 暂停/继续，R 重播，S 保存，Q 关闭
# --start-at 5.689184385484883 --paused 可停在左臂第 1 个停点
env -u MUJOCO_GL /home/tang/Project/Stark/stark_sdk_py/.venv/bin/python \
  view_calibration_setup.py --trajectory artifacts/calibration_motion/trajectory.json --speed 1

# 复核当前结果，不连接硬件
/home/tang/Project/Stark/stark_sdk_py/.venv/bin/python verify_calibration_motion.py

# 在新目录中重新生成，不覆盖当前轨迹
MUJOCO_GL=egl /home/tang/Project/Stark/stark_sdk_py/.venv/bin/python \
  plan_calibration_motion.py --board-center 1.0 0 0.82 --min-board-fraction 0.30 \
  --sample-power 18 --output artifacts/board_facing_rebuild
/home/tang/Project/Stark/stark_sdk_py/.venv/bin/python \
  verify_calibration_motion.py --plan artifacts/board_facing_rebuild/trajectory.json
```

当前整机图为 `artifacts/calibration_motion/near_board_left_overview.png`，对应双腕图为 `near_board_left_cameras/both_wrists_sim.png`；右臂第一停点示例在 `near_board_right_cameras/`。`--render 输出路径.png` 保存当前整机和双腕图后退出。全部标定原图在 `captures/left/` 和 `captures/right/` 中。

静态场景支持 `--board-center X Y Z`。回放轨迹会自动读取 JSON 中的固定板位，不允许同时用命令行覆盖，避免板位与轨迹不一致。生成器默认使用本次板位、每臂 262,144 个候选关节样本和每张至少 30% 板面占比。
