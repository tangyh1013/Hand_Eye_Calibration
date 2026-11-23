# 腕部相机离线内参和手眼标定

算法输入为现有仿真 PNG、Q12-800-60 的 11×8 内角点及 60 mm 格长、每张图片对应的 `T_base_gripper_planned`。左右相机分别使用 48 张拟合图估计参数，保留各 6 张验证图；仿真相机位姿、预测角点、板的基座位姿不参与拟合，只在结果生成后用于评估。

实现步骤：从 PNG 重新检测角点 → 内参/畸变 → 每帧板到相机位姿 → 手眼 `T_gripper_camera` → 独立验证图重投影和固定板一致性检查。当前仿真使用鱼眼模型；真实出厂矫正图需使用与其输出一致的模型，仿真参数不能直接当作真机内参。

统一使用米和弧度；`T_A_B` 表示将 B 坐标转换到 A。光学坐标为 X 向右、Y 向下、Z 向前；腕部为 `arm_link7_l/r`。固定板关系为 `T_base_gripper @ T_gripper_camera @ T_camera_board = T_base_board`。左右腕相机相对位姿会随双臂动作变化，不输出一个恒定的双目外参。

实现与接口依据：[OpenCV 鱼眼模型](https://docs.opencv.org/4.x/db/d58/group__calib3d__fisheye.html)、[OpenCV 手眼标定](https://docs.opencv.org/4.x/d9/d0c/group__calib3d.html#gab96acc683b63fc4d16cbbf72f6a1b0ef)。
