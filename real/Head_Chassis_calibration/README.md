# 联合外参真机入口

当前入口已迁移为 `joint_calibration` 的完整参考流程；直接调用同级
`eno-navigation-cpp` 的原生 MoveToPose 和公共 SDK 适配，不再使用旧的 Python
轮速积分换站。SDK 为 `feature/odom_estimator` 加 EEPROM 读取接口。

在 Hand_Eye_Calibration 根目录：

```bash
bash real/Head_Chassis_calibration/run.sh --group front --check
bash real/Head_Chassis_calibration/run.sh --group front
# 或后向四相机
bash real/Head_Chassis_calibration/run.sh --group rear
```

`head_chassis_sim_to_real.py --group front` 与 run.sh 相同。启动只检查并预览，
在网页确认后开始；不再接受旧入口的 `eth0 --execute --speed` 参数。
网卡、物理相机 ID 在 `joint_calibration/configs/<group>/hardware.json`。
前向底盘 ID 当前仍为 null，会阻止运行，不能填入后向 `chassis_left/right` 代替。

底盘及四轴腰部运动，12 站/96 姿态。应用由 SDK 的 mobile_base/waist 控制器负责，
没有注册双臂控制器。保留参考的控制限值、Hold 和取消回执；全机底层 DDS 行为
仍由 SDK 决定。相机逐路读取 EEPROM 内参，缺失或校验失败不启动运动。

结果在 `output/joint_calibration/sessions/` 及 `output/joint_calibration/config/`。
所有运行命令、依赖和数据说明见[工程 README](../../README.md)。
此目录其余旧控制/格式辅助模块仅保留供历史数据及旧测试使用，新入口不调用它们。

## 头部前双目逐组采集

终端菜单选择 `3`，也可以直接指定组别：

```bash
bash real/Head_Chassis_calibration/run.sh --group head-front --web-host 0.0.0.0 --web-port 8088
```

使用落地的 800 × 600 mm 标定板，格宽 60 mm。两路预览均检测到完整棋盘后，
点击「保存一组」。每组包含原生 PNG、88 个角点、每路曝光时间和可用的只读电机反馈，
写入 `output/joint_calibration/head_front/`。在网页点击「结束采集」释放相机。

采集会把当前机器的 `output/joint_calibration/intrinsics_cache/head_front.json`
附到会话目录。该文件记录左右 Mei 内参、原始 CRC 检查结果，以及
`T_left_from_right` 双目变换。

## 头部前双目单站自动拍摄

```bash
bash real/Head_Chassis_calibration/run.sh --group head-front --auto-capture --web-host 0.0.0.0 --web-port 8088
```

将机器人置于 pose2，双臂保持 pose2，固定底盘和大板。摆板可参考轨迹的
`board` 配置，板底印刷边在机器人前方约 1.25 m，板面与地面约 80°。
两路都识别完整棋盘且腰部反馈有效时，可在网页点击「开始自动拍摄」。
采集使用已有的 48 点固定底盘轨迹，每个点连续停稳后自动保存左右原图和实测姿态。
正常完成后腰部回到 pose2。数据写入 `output/joint_calibration/head_front/`。
