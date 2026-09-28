# W1 普通 RGB 相机手眼标定工程计划

日期：2026-09-22。状态：完成源码调研与方案设计，尚未实现采集程序、连接硬件或产生标定结果。

## 目标与第一版范围

固定 800 × 600 mm 棋盘格、底盘和躯干，通过机械臂改变手腕相机位姿，先完成一个手腕相机的采集—离线求解—独立验证，再复制到另一侧。用已验证的手腕相机确定固定棋盘格相对于 body_face 的位姿，进而求躯干左右相机外参。大板不需要固定到手上。

第一版是可离线重算、可追溯的标定工具。机械臂使用已有、经过验证的操作方式摆位，采集程序不争抢运动控制权。自动运动采集是后续功能，不是首版前提。

## 已核实的工程事实

- SDK：`/home/tang/Project/Stark/stark_sdk_py`。
- `example/cfg/camera_demo_config.json` 配置四个请求轨道：left_eye/right_eye 为 1280×720@30，left_wrist/right_wrist 为 640×480@30。这只是请求配置，实际帧尺寸、轨道与实物对应关系须现场核实。
- `example/real/camera_demo.py`、`media/frames.py` 和 `media/latest_buffers.py` 提供 WebRTC I420 接收、轨道标识、timestamp_us、RGB 转换和最新帧缓存。已有 MP4 演示不保存完整的图像—关节配对记录，不能直接作为标定数据集。
- `control/kinematics_chain_controller.py:get_state()` 原子复制 observed positions/velocities/torques 及 tick；tick 可能是 DDS tick 或 SHM 发布计数，不能直接当作相机曝光时间。
- `dynamics/arm_kinematics.py:ArmKinematics.forward_kinematics` 返回模型根坐标系中的位置与 quat_wxyz，并非自动返回 body_face 坐标系中的位姿。
- `telemetry/store/dds_tap.py` 有 DDS 订阅能力，`example/real/verify_connection.py` 演示订阅 rt/lowstate。优先研究只读反馈接入，避免为了采集而创建第二套控制器。
- SDK 的 descriptor 是私有 URDF 子模块；当前目录仅有 .git 元数据，没有展开的模型。不同示例配置引用不同拆分模型，不能直接假定它们与实机一致。
- 当前存在的候选整机模型：`/home/tang/Project/Stark/stark_urdf/scout_w1/scout_w1_hand2_urdf/urdf/scout_w1_0603_with_cameras.urdf`。
- 该模型两条机械臂从 body_face 出发，躯干 left_camera_link/right_camera_link 固定到 body_face。手腕相机尚未建模；左掌 palm_link 固定连接 arm_left_link7，右掌 r_palm_link 经 arm_right_link8 固定连接 arm_right_link7，不能假设左右安装偏移一样。
- 在所查看的 SDK Python 源码和示例中未找到 chessboard/solvePnP/calibrateHandEye 流程。SDK AGENTS.md 提及的 sibling stark_calibration 在本次所查目录中未发现；不能假定其预检工具已经可用。

源码约束：米、弧度；SDK 四元数 wxyz，Pinocchio 的数组边界通常为 xyzw；复用 SDK 转换工具。新轨迹必须遵守 SDK 的 preflight 与硬件保护要求。此次只做读取与计划文件编写。

## 坐标系与数学约定

统一 `T_A_B` 表示将 B 坐标转换到 A：`p_A = T_A_B @ p_B`，保存 4×4 矩阵，同时记录 parent_frame/child_frame。不使用没有方向定义的 camera_pose 字段。

- B：body_face。
- E_L/E_R：候选 arm_left_link7/arm_right_link7；核实相机实际刚性安装位置后锁定。
- C_L/C_R：左右手腕 RGB optical frame，x 右、y 下、z 前。
- C_TL/C_TR：躯干左右 RGB optical frame。
- P：棋盘格原点和轴向，角点编号在跨帧、跨相机中一致。

首版输出四个固定变换：T_E_L_C_L、T_E_R_C_R、T_B_C_TL、T_B_C_TR。两条手腕相机相对于 body_face 的变换随关节角变化，由 FK 与固定外参组合得到，不能导出成固定躯干变换。

手腕求解：输入每帧 T_B_E 与 PnP 给出的 T_C_P，求 T_E_C；固定板应满足 `T_B_P = T_B_E @ T_E_C @ T_C_P`。使用 OpenCV calibrateHandEye 时严格对应 gripper2base 与 target2cam 参数方向。

躯干传递：先由手腕估计 T_B_P，再求 `T_B_C_T = T_B_P @ inverse(T_C_T_P)`。在同一个固定板会话中，机器人基准与板均不变时，不要求两相机严格同时曝光，但必须使用同一物理棋盘格坐标定义；移动板或基准后不得沿用旧 T_B_P。

全模型 FK 用 `inverse(T_root_B) @ T_root_E` 得到 T_B_E。按关节名字映射数据，不能把七关节数组直接塞进整机模型，也不能忽略模型 nq/nv 的差别。拆分模型须另行核实根坐标系与整机 body_face 的关系。

依据：[OpenCV calib3d 官方文档](https://docs.opencv.org/4.x/d9/d0c/group__calib3d.html)。

## 实际操作与阶段成果

| 阶段 | 操作 | 可交付成果与验收 |
|---|---|---|
| M0 配置锁定 | 核实板子单格边长/内角点数、四路相机身份/内参、URDF 版本、关节映射和末端坐标系 | 配置清单与模型哈希；不存在未知尺寸或未经核实的轨道映射；FK 坐标系验证通过 |
| M1 只读连通与预览 | 接收图像与关节反馈，显示轨道、分辨率、帧更新、状态 tick 与角点 | 能显示角点顺序和坐标轴、保存一张正确图像与反馈；掉线/旧帧不记为有效样本 |
| M2 单腕数据集 | 固定板/底盘/躯干，先选视野更好的一只手；移动、停稳、检查、保存 | 建议 20–30 个有效训练姿态，另留 5–10 个独立验证姿态；数量只是起点，还须有不同旋转轴和有效角度跨度 |
| M3 单腕外参 | PnP、异常样本诊断、手眼求解、保留集验证 | 一个 T_E_C，角点叠图、样本排除理由、重投影误差与固定板位姿一致性报告；可脱离机器人重算 |
| M4 双腕完成 | 同样流程采另一侧；在同一固定板会话中比较两臂估计的 T_B_P | 两个独立手腕外参及左右链路一致性报告；不能把复制配置当作另一侧标定 |
| M5 躯干外参 | 使用已验证手腕定位固定板，躯干左右相机观察它；可换板位置形成多个独立会话，每次重新估计 T_B_P | 两个 T_B_C_T，逐会话一致性、左右手传递差异和验证集报告 |
| M6 工程交付 | 导出四个外参及新增/修正相机固定关节片段，演示坐标转换 | 可加载的 extrinsics.yaml、URDF 片段、使用说明与独立验证报告；明确目标精度是否达到 |

采集时以实际反馈判断停稳，并连续记录采集前后的 q/dq/tick 与本机单调接收时间。相机保存原 timestamp_us 和本机接收时间；其时钟域/曝光语义未经确认前不能直接与关节 tick 比较。停稳等待需要覆盖实测视频延迟与队列残留；静态采样降低同步敏感性，但不能证明任意延迟下都有效。

图像保存为解码后的 PNG，避免再编码为 MP4 带来额外损失；WebRTC 上游若已压缩，PNG 不会恢复原始传感器图像。保存原帧，叠加角点的图片另存。

普通棋盘格需防止角点原点翻转及平面 PnP 歧义。预览标出原点/轴向，用物理方向标记和连续性检查统一编号；多解时检查正深度、重投影和跨视角一致性，不凭单个低误差值认定可靠。

## 验证与验收口径

每个报告至少包含：有效/拒绝样本数量、拒绝原因、角点像素残差分布、姿态覆盖、保留集固定板平移/旋转残差（mm/deg）、重复采集外参差异及跨相机一致性。毫米只用于报告，存储仍用米。

建议将约 0.5 px 重投影 RMS、约 5 mm / 0.5° 的保留集固定板一致性作为初轮工程参考目标，不是设备精度承诺或已经通过的验收标准。最终阈值须结合工作距离、640×480 手腕图像的实际质量及用户任务要求锁定，报告要同时给出 P95/最大值和超限样本，不以平均值掩盖失败。

一致性检验不能证明绝对精度。若最终任务要求抓取/接触精度，需用独立测量或已知三维参照验证；接触验证还需单独标定 TCP，不把 TCP 偏差归为相机误差。先离线检查，再讨论实机接触操作。

## 建议工程结构（以下为待实现设计）

```text
Hand_Eye_Calibration/
  pyproject.toml
  README.md
  configs/                 # 板、相机、模型与流映射；相机各用各自内参
  src/hand_eye_calibration/
    cli.py                 # doctor / preview / capture / solve / validate / export
    adapters/              # SDK 图像与只读状态接入
    dataset.py             # 会话、样本、版本与完整性
    kinematics.py          # 命名关节映射和 body_face 相对 FK
    board_pose.py          # 角点、顺序、PnP 与图像质量
    hand_eye.py            # 手腕固定外参求解
    torso.py               # 固定板坐标传递
    validation.py          # 保留集、重复性、跨相机验证
    export.py              # YAML 与 URDF 片段
  data/<session_id>/       # 原图/状态/元数据，不纳入普通源码版本管理
  results/<run_id>/        # 外参、指标、可追溯报告
  tests/                  # 变换方向、关节映射、陈旧数据、合成数据求解
  tasks/plan.md
  tasks/todo.md
```

依赖 SDK 的公开能力；离线求解不应初始化硬件控制器。实现前锁定兼容的 Python、SDK、OpenCV、Pinocchio 版本。暂不重建控制系统、不把 ROS 或大型 GUI 作为前置条件。后续若找回 stark_calibration，再评估共用数据格式或合并离线模块。

单个会话至少保存：schema_version、机器人与相机身份、轨道标识、实际分辨率、内参/畸变模型与哈希、板几何与原点定义、URDF 路径和哈希、SDK/工具版本、所选 B/E/C/P 坐标系。单个样本保存原图路径、frame_timestamp_us、本机接收时间及其时钟说明、原始 observed q/dq/tick、关节名称、采样窗口、派生 T_B_E、角点、质量指标和 train/validation 标签。结果关联输入样本清单与排除记录。

导出 URDF 时优先使用明确的 optical frame。现有 camera_link 的轴向与光学轴映射需核对，不能直接覆盖 rpy 或新增第二个父关节造成非树结构；先生成可审阅的片段或副本，不修改 SDK 原模型。

## 待补充资料

1. 普通 RGB 相机各自型号、序列号、K/D、畸变模型、实际输出分辨率和是否已去畸变；不能假定之前鱼眼的内参适用于换回的 RGB 相机。
2. 棋盘格横纵内角点数、单格实测边长、平面度及可识别的原点方向。
3. 两个手腕相机实际安装在什么刚性部件上，朝向及遮挡情况。
4. 当前实机使用的 URDF/关节标定版本、是否存在关节零偏修正，SDK 运行在本机还是机载 NUC，视频与状态的实际接收环境。
5. 最终应用工作距离与允许的三维误差，用于确定正式验收标准。

## 下一步

先实现 M0/M1：配置检查 + 只读预览 + 一组图像和反馈保存。只有这些数据可靠后，进入首只手腕的多姿态采集和离线求解。
