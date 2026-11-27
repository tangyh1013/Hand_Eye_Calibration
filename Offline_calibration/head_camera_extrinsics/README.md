# 头部相机外参：实测关节与原生图像

固定已读取的 Mei 内参，求左右头部相机相对躯干 `body_face` 的位姿，
同时估计 Q12-100-6 标定板相对 `r_wrist` 的刚性安装变换。标定完成后立即验证预留图片并生成效果图。
纯离线运行，不访问相机设备，不连接机器人，不读取或控制腰部电机。

## 坐标与求解

所有 `T_A_B` 都将 B 坐标转换到 A；平移单位米，旋转右手系。
相机光学坐标为 X 向右、Y 向下、Z 向前。

```text
X_eye = T_body_face_camera_eye
G_i   = T_body_face_r_wrist_i = FK(q_measured_i)
Y     = T_r_wrist_board
C_i   = T_camera_board_i

X_eye @ C_i = G_i @ Y
predicted_pixel_i = Mei_project(inverse(X_eye) @ G_i @ Y @ board_point)
```

输出 `T_body_face_camera` 可把相机三维点变换到躯干坐标。
像素需要结合内参及深度先还原为相机三维点，不能直接乘 4×4 矩阵。
此处不是移动底盘/世界外参，换到其他参考系需另有对应变换。

1. 核对上一轮内参验证的输入 SHA256、EEPROM 快照、原始图片哈希与分组。
2. 用采集时保存的 `robot_model.urdf` 和每目曝光时配对的 `observed_q_rad` 重算 FK；
   核对关节反馈插值及已记录腕部矩阵。绝不使用 `desired_arm_q_rad` 作为观测。
3. 仅使用原 `fit` 图片的板中心轨迹初始化相机位姿及安装位置，再统一无编码棋盘的编号方向。
   不使用仿真相机位姿或装配值。棋盘四种等价角点编号对应不同的板坐标表示，不改变相机外参。
4. 固定 K/D/xi，联合优化两个相机位姿及一个共享板安装变换，共 18 个参数。
   使用原始像素域普通最小二乘；不调节关节零位，不按误差删除图片/角点。
5. 参数保存后，用预留 `validation` 图片对应的实测关节直接预测像素。
   验证时不重新拟合连续板位姿或任何相机/安装参数，只处理四种离散棋盘索引歧义。
6. 另外比较图像 PnP 与 FK 的板中心/姿态一致性，以及求出的双目相对位姿与 EEPROM 相对位姿。
   跨目图像检验用一幅图的板位姿预测另一目的像素，不用机器人 FK；假设停留期间板位静止，曝光差另存。

最少要求每目 31 张 fit、6 张 validation 有效图。未检测完整棋盘的图记录为失败，不计入误差均值。
中心轨迹线性系统和最终参数雅可比均检查可观测性；退化数据拒绝求解。

坐标约定参考：[OpenCV hand-eye calibration](https://docs.opencv.org/4.x/d9/d0c/group__calib3d.html)。
Mei 投影复用 `../verify_intrinsics/mei.py`，该实现已核对 OpenCV omnidir 公式。

## 输入和结果

输入为已完成的头部采集目录，以及 `verify_intrinsics` 输出目录。
复用经过原图检测和哈希核对的角点、逐图 PnP 初值，不重复生成角点或改变内参。
右腕安装关系是未知量；图像中棋盘仍需为 11×8 内角点、6 mm 格距。

入口为 `calibrate.py --dataset <采集目录> --intrinsics-verification <内参验证目录>`。
默认在工程 `output/Offline_calibration/head_camera_extrinsics/head_<UTC时间>/` 创建新目录，
也可用 `--output` 指定新目录；已有目录不会被覆盖。
122 容器内路径前缀是 `/root/application_ws/Hand_Eye_Calibration`，
宿主机对应 `/home/eno/application_ws/Hand_Eye_Calibration`。

| 文件 | 内容 |
|---|---|
| `extrinsics.json` | 左右正向/逆向相机外参、板安装变换、内参、拟合诊断、FK 核对、源码/输入哈希 |
| `T_body_face_head_forward_left/right.txt` | 两个相机到躯干的 4×4 矩阵 |
| `T_r_wrist_board.txt` | 棋盘到右腕的 4×4 矩阵 |
| `validation_summary.json` | fit/validation 分组统计、双目相对位姿、失败列表 |
| `per_image.csv/jsonl` | 逐图误差、观测/预测像素、实测关节、FK、图像板位姿 |
| `validation_summary.png` | 留出图的像素误差分布及逐图误差 |
| `validation_overlay_median/worst.png` | 留出图中位/最差样本的原图及角点叠加 |
| `stereo_image_validation.json`、`stereo_crosscheck.png` | 本次与 EEPROM 相对外参的跨目预测对照 |
| `report.md` | 中文结果报告及矩阵 |

## 如何理解精度

主验证指标是未经逐图位姿优化的 **留出图像像素预测 RMS/P95**。
板中心一致性 mm、姿态一致性角度是图像 PnP 与机器人 FK 的差异，不能当作外部测量的绝对精度。
外参是当前 URDF、关节零位、结构刚度和固定头部状态下的有效外参，残差包含这些来源及时间配对误差。
未覆盖区域不属于验证范围。没有指定应用误差阈值时，报告数值而不宣称整体“合格”。

EEPROM 双目外参只作对照，不约束拟合。如果它与实拍不符，保留原始数值和差异，
不为降低对照误差而反转四元数或修改 EEPROM。应另核对生产标定写入约定或模组装配变化。

依赖 NumPy、SciPy、OpenCV、Matplotlib、PyYAML；离线求解不需要 SDK 或 MuJoCo。
`python -m unittest Offline_calibration.head_camera_extrinsics.test_solver -v` 检查已知外参恢复、
棋盘索引歧义、验证数据隔离、退化轨迹拒绝，以及刻意引入的关节/双目旋转误差能被检出。
