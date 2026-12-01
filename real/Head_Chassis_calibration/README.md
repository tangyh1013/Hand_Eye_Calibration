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
