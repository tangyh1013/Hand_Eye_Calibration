# 联合标定迁移边界

## 来源与所有权

本地参考：`eno-navigation-cpp` 的 `bb59d19`，已包含此前从 107 获取并在本地验证的
相机相关改动。本次没有 SSH 连接、修改或上传到 107。

SDK 基线为 `origin/feature/odom_estimator` 的 `7629ae23`。获取到的
`origin/master` 为 `954a4968`，尚无 EEPROM 读取接口；因此将原始
`feature/camera_eeprom` 的 `5e22c038` 完整 cherry-pick 为本地 `d0ea3b72`。
只新增/修改 media 内参类型、解析/读取、CameraSet 和对应测试，里程计实现不变。

本机物理仿真另复现了 SDK 仿真时钟的两个问题（修复提交 `63bc7262`）：独立里程计线程更新快于当前
控制回调固定时间时，状态新鲜度被误判；Unix 纳秒用浮点分母换算又可能产生
约 0.24 微秒的负 age。SDK 增加 `ReceivedClock.latest_ns()` 供新鲜度检查使用，
统一以整数纳秒比例转换秒。控制回调的时间固定语义、真实数据的超时/倒退保护
不变。离线测试覆盖短时间和 Unix 时间，以及数据/心跳陈旧情况。

`joint_calibration/src/eno_calibration` 来自参考的 `camera_calibration/src`。
保留 Python 标定算法、契约、线程生命周期、网页、物理/真机适配与确定性输入。
源文件校验与局部修改列表在 `joint_calibration/PROVENANCE.json`。
没有拷贝参考工程的运行记录、历史测试输出、导航 C++ 算法或构建二进制。
导航工程的原模块保持原样，当前入口的 PYTHONPATH 不包含该旧模块。

## 完整调用链

| 阶段 | 新工程负责 | 同级依赖及边界 |
|---|---|---|
| 启动 | real/sim run.sh → tools/launch.py → application.main | 显式解析同级 SDK/nav；Python 3.11；不自动安装/构建 |
| 会话 | workflow.Session：preview → ready → start → capture → solve → export；取消/错误保留证据 | 原 Session 状态机保持；只改默认输出位置 |
| 预览 | simulation.generated_scene/worker 或 sdkpy.preview_worker；web server | LivePreview 单一接收者；SDK 四路相机统一 FrameSlot/DataService |
| 真机内参 | sdkpy.intrinsics.resolve → CameraSet.load_argus_calibrations/frame_calibrations | 原 SDK CRC/序列号/Mei 参数；启动前读取，逐相机 remap；不混入控制回调 |
| 运动 | sdkpy.MotionService，100 Hz 回调；物理 lo、真机 hardware.json 的网卡 | eno_sdkpy.SdkSession → SDK advanced_mobile_base/advanced_waist；原生 MoveToPose/TaskRuntime/ExecutionService |
| 换站/驻车 | 原参考 station_targets、WheelParking、停稳判据 | SDK wheel/IMU odometry → eno_localization.SdkOdometryService；不复制导航控制器 |
| 曝光与关节 | Capture 的单一 VideoPreview 读者、CameraClockBridge、JointTimeAligner | 四路同组曝光，采集时必须实测停稳；拒绝旧帧/错误时钟；保留 source domain |
| 物理模拟 | physics_sim 在 SDK se1_mujoco_sim 增加板、相机和腰部 IMU | SDK 原动力学及 DDS 仿真；eno_mujoco.CameraPublisher 的独立渲染进程；控制不读图像 |
| 求解 | solver.Problem，独立进程；72 train / 24 validation | 仅角点、实测 q、名义链；不使用仿真真值/里程计作为外参真值 |
| 退出 | 原 SDK stop → 线程/设备关闭 → 确认 shutdown receipt | 不对未确认关闭的真机 DDS 进程强制 kill；故障不改限位/门限来绕过 |

没有加入 ROS 控制宿主。当前迁移的运行入口为 SDKPy，ROS 不是必需依赖。

## 有意的局部变化

- `paths.py` 只定义工程、同级 nav 和 output 所有权。MoveToPose 使用 nav 原生库和
  nav 配置，加本项目的 motion_app.yaml；manual_worker 仍调用原共享 SDK Application。
- 所有采集结果在 `output/joint_calibration/`。成功后保留内参证据、硬件/计划配置、
  原图与矫正图、曝光与关节数据、拟合及导出；失败/取消保留完整原始诊断。
- 真机必须取得每个物理 ID 的 EEPROM 参数；不再将配置中的文档示例 K 当作实机
  内参。当前格式只支持 SDK 所述 Mei k1/k2/p1/p2/xi，非零 k3/k5/k6 明确拒绝。
  图像必须是 EEPROM 标定图的全幅缩放，裁剪/ISP去畸变不能套用这个接口。
- 旧冻结 MJB 包缺失，预览从当前 SDK 完整模型生成，保留可见机器人外壳。
  预览根 body 根据模型采用 chassis_base，名义链从模型提取，记录模型哈希。
  `--render-only` 对完整计划实际渲染并检测，再拟合及留出验证；显式标记无动力学。
- `head_chassis_sim_to_real.py` 主入口转入新流程。旧辅助模块保留供旧数据及测试，
  新流程不调用其 Python 轮速积分/简化换站实现。
- Python OpenCV 限定 4.x。参考的 cubemap unprojection 使用 undistortPointsIter，
  OpenCV 5 已不提供该接口。未通过减少检测角点或更换投影模型掩盖版本问题。
- Python OpenCV 固定为本次验证的 4.12.0.88；SDK 安装完成后再装本模块依赖。
  SDK 里程计所需 TLM 客户端来自 `feature/odom` 的 d0085339，仅构建客户端并
  通过 SDK 官方安装器装入本地虚拟环境；系统 TLM 服务、107 均未修改。
- 旧 `front_base.Parking` 改用 SDK 公共配置解析器取得当前 URDF 轮距，保持历史
  数据辅助代码在新 SDK 分支可测；新运行入口仍不调用旧 Python 底盘控制器。

## 保留的限制

每组要求四路不同物理相机全部就绪。2026-12-01 在 186 上按 SDK demo 和实拍确认
`chassis_left/right` 实际朝前，已绑定 front；没有独立后向底盘双目的证据，rear
保持未绑定。本机无真实 Argus 相机；186 的成像及环境验证另见
[部署说明](DEPLOYMENT_186.md)，未执行硬件运动验收。

CAD 旧外壳无光学孔，模拟传感器沿用参考的外壳排除策略；总览显示外壳。
此输出验证算法/坐标/流程，不是实物遮挡、接触或动力学稳定性证明。
物理模型沿用当前 SDK se1_mujoco_sim；旧 SW1 V2 URDF 运动学工具仍单独保留。

参考真机站位累计里程漂移 >2 mm / .002 rad 为 record-only；原实测停稳、反馈新鲜度、
50 ms 控制间隔、视觉质量及取消语义仍保持。没有在迁移中宣称累计漂移受到硬约束。
参考工程已有模拟执行转向速度/力矩与 URDF 机械边界不同的记录（其
camera_calibration/docs/INTEGRATION.md）；不能把模拟拟合成功解释为实机机械验收。

实际测试结果和依赖位置见[本机验证报告](LOCAL_VALIDATION.md)。
