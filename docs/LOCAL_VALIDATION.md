# 本机联合标定验证（2026-12-01）

本次仅操作本机。没有 SSH 连接或修改 10.46.106.107，没有向 GitLab 推送提交，
没有执行真机运动。以下精度来自模拟图像，不代表实机标定精度。

## 版本与环境

- SDK：`feature/odom_estimator`，基线 `7629ae23`；EEPROM 读取合入提交
  `d0ea3b72`，仿真里程计新鲜度修复 `63bc7262`（当前 HEAD）。用户未跟踪的
  `projects/` 保留。EEPROM 原始提交为 `5e22c038`；当前 origin/master 没有该接口。
- 导航依赖：`eno-navigation-cpp`，`bb59d191da4e449b0c581e412de74e55662e7877`。
  本次只构建被忽略的依赖和原生库，没有修改其源码。
- Python 3.11.15、MuJoCo 3.3.7、OpenCV Python 4.12.0.88、NumPy 2.2.6。
- TLM 客户端：`feature/odom` 的 `d0085339`，Python/C++ 同版本安装到 SDK `.venv`。
  系统 TLM 服务未更新。原生 OpenCV 开发库为 4.5.4。
- RTX 4090：通过 `__EGL_VENDOR_LIBRARY_FILENAMES` 指定 NVIDIA EGL。默认 Mesa
  llvmpipe 曾导致仿真反馈超时；切换实际 GPU 后完整通过，没有放宽反馈/控制门限。

## 已完成验证

| 项目 | 结果 |
|---|---|
| 标定模块与旧 Head_Chassis 辅助代码回归 | 165 passed，另有一条 hppfcl 弃用警告 |
| SDK 仿真时钟、轮式里程计及控制器回归 | 121 passed |
| SDK EEPROM/相机专项 | 18 passed |
| 导航原生库构建、data_service_contract | 构建成功，1 passed；模块边界检查通过 |
| 静态检查 | 修改代码 Ruff、Python 编译、Shell 语法、git diff --check 通过 |
| 真机只读预检 | 正确报告缺少本机 Argus 相机库；前向另缺两路物理绑定；控制依赖检查无错误 |
| HTTP 预览/取消 | 四路 MJPEG、整机 MJPEG、静态页面可访问；无 token 的开始请求被拒绝；取消正常关闭、未开始运动 |

SDK 的全量离线门禁**未全部通过**：在 1856 passed 后，
`tests/unit/dynamics/test_shipped_friction_baseline.py::test_shipped_runtime_is_selected_current_urdf_20260916`
因现有 `calibration/arm_friction/runtime.json` 缺失而失败。没有创建假的摩擦参数文件，
没有跳过该测试来宣称全量门禁通过。

## 全轨迹图像与标定

每次完整验证均为 12 个底盘站位、96 个四轴腰姿、384 张四相机图像；
72 个姿态拟合，24 个姿态独立留出验证。全部图像均实际渲染，并检测到 88 个内角点。
求解只使用图像测量与关节数据，拟合后才与模拟安装真值比较。

| 流程 | 拟合 RMS / px | 留出 RMS / px | 参数秩 | 最差安装平移误差 / mm | 最差安装转角误差 / ° |
|---|---:|---:|---:|---:|---:|
| 前向光学回归（不步进物理） | 0.144604 | 0.147654 | 98/98 | 0.278 以下 | 0.01285 以下 |
| 后向光学回归（不步进物理） | 0.152589 | 0.153495 | 98/98 | 0.669 以下 | 0.02276 以下 |
| 前向 SDK / DDS / MuJoCo 完整物理流程 | 0.143277 | 0.146194 | 98/98 | 0.348539 | 0.012485 |

完整物理流程经过原生 MoveToPose 的 12 次成功换站、实际 SDK 关节反馈、曝光采集、
求解和配置导出；`shutdown.json` 为 `closed=true, cancelled=false`，没有活动参数边界。
物理流程没有注入腰轴零偏，估计的可观测零偏误差最大 0.01551°。
后向完成全轨迹光学验证，未另外重复完整物理控制流程。

以下路径均相对工程根目录：

- 完整物理采集：`output/joint_calibration/sessions/20261201-133017-front-ff412b/`。
  `dataset/` 保留 384 张图、曝光对应实测 q、时钟域、计划、控制与换站配置、
  换站报告及关闭回执；`fit/` 保存拟合和验证结果，`config/` 保存导出配置。
- 前向光学：`output/joint_calibration/optical_validation/20261201-131038-front/`。
- 后向光学：`output/joint_calibration/optical_validation/20261201-131545-rear/`。
- 汇总和四相机效果图：`output/joint_calibration/validation/physical-front/`。
- HTTP 预览图像、报告与日志：`output/joint_calibration/validation/web/`。
- 测试、构建及失败尝试日志：`output/joint_calibration/validation/`。

## 运行边界

上述本机迁移测试时前向底盘通道为 null；后续 2026-12-01 部署到 186 后，按 SDK
demo 和实拍确认该机 `chassis_left/right` 朝前，更新了 front 绑定，rear 保持未绑定。
该设备证据见 [186 部署说明](DEPLOYMENT_186.md)。本机没有真实 Argus 相机，
本节仿真结果不能验证机械运动。

仿真沿用当前 SDK 完整模型，名义坐标链由该模型生成。旧 CAD 外壳没有光学孔，
相机渲染排除部分外壳，总览保留外壳，因此这些图像不能证明实物不存在遮挡。
参考移动流程未启用障碍物避让；仿真完成不能作为实机碰撞或动力学验收。
控制超时、停稳、Hold 和取消语义均保持，详见迁移说明。

## 本机构建依赖存放位置

运行依赖不存放在可清理的数据目录：

- 原生开发依赖：`../eno-navigation-cpp/build/calibration-dependencies/sysroot/usr`。
- 导航原生库：`../eno-navigation-cpp/adapters/sdkpy/build/`。
- TLM 客户端源包：`../stark_sdk_py/.venv/native/calibration-tlm-package/`。
- 已安装 TLM：`../stark_sdk_py/.venv/native/stark-telemetry/`。

原生库重新链接后通过 ctest 和依赖检查，动态依赖不再引用本项目 output。
Python/TLM 导入路径也已核对。构建脚本可显式传入上述 sysroot 的 CMake 前缀；
常规启动不会触发编译或安装。
