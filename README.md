# Hand_Eye_Calibration

相机联合外参标定的入口、配置、采集与离线求解在本工程中。运行时直接使用同级
`eno-navigation-cpp` 的 MoveToPose、统一数据服务、SDK 适配和 MuJoCo 相机模块。
SDK 使用 `feature/odom_estimator` 加 EEPROM 读取提交；不需要 ROS。

```text
workspace/
├── Hand_Eye_Calibration/
├── eno-navigation-cpp/
└── stark_sdk_py/
```

本机 `stark_sdk_py` 是指向 `Stark/stark_sdk_py` 的同级软链接。路径不同时可显式设置
`ENO_NAVIGATION_ROOT`、`SDK_ROOT` 和 `SDK_PYTHON`，不会搜索旧开发目录。

## 启动

在本工程根目录执行：

```bash
# 本机 RTX 4090 的 EGL 驱动选择；其他主机按其已安装显卡驱动配置
export __EGL_VENDOR_LIBRARY_FILENAMES=/usr/share/glvnd/egl_vendor.d/10_nvidia.json
# 仿真网页：选择前向，预览整机及四路图像，点击开始后进行物理仿真采集和求解
bash sim/Head_Chassis_calibration/run.sh --group front
# 后向方案
bash sim/Head_Chassis_calibration/run.sh --group rear

# 真机只读检查：不启动相机、不连接控制器
bash real/Head_Chassis_calibration/run.sh --group front --check
# 真机交互界面；先确认四路图像、板位，再在网页上开始
bash real/Head_Chassis_calibration/run.sh --group front
```

网页默认端口 8088；启动时打印地址，可用 `--web-host` / `--web-port` 指定。
省略 `--group` 会在终端选择 front/rear。程序不会在打开网页时自动开始标定运动。
真机预览与正式采集共用四路相机连接。预览起流后读取并锁定各路曝光和增益。
预览同时只读订阅 `rt/lowstate`。网页分别显示底盘与腰部停稳及各路曝光锁定。
两项和棋盘检查均通过才能开始。点击开始后确认遥控退出，用各路新画面复核棋盘和停稳。
可选遥控也必须由用户在界面启用。

`real/Head_Chassis_calibration/head_chassis_sim_to_real.py` 转入同一个新入口，使用
`--group front --check` 等参数。旧的 `eth0 --execute --speed` 参数不再用于此入口。
网卡配置在 `joint_calibration/configs/<group>/hardware.json`，默认 `eth0`。

**当前真机配置对应 186 的前向四目。** 2026-12-01 按 SDK 相机 demo 核对，
实拍确认 `head_forward_left/right` 和 `chassis_left/right` 同向朝前；前向逻辑
`chassis_front_left/right` 因此绑定到 SDK 的 `chassis_left/right`。
SDK 名称没有注明底盘朝向，不能将参考工程的旧安装位置套用到另一台机器。
186 未发现独立后向底盘双目，后向两路保持 null 并阻止真机运行；仿真两组均保留。
换机器需核对安装朝向。部署信息见 [186 部署说明](docs/DEPLOYMENT_186.md)。

## 数据与算法

每侧 12 个底盘站位 × 8 个四轴腰部姿态，共 96 次四相机曝光、384 张图，
72 个姿态用于拟合、24 个留出验证。板为 Q12-800-60，800×600 mm，60 mm 格宽，
11×8 内角点，竖直固定、下边缘着地。底盘和四轴腰部均按参考方案运动。
这不是之前“固定底盘、只动腰”的旧流程。

采集使用原生 1632×1264、30 Hz。首次使用真机相机组时通过 SDK 读取并校验各路 EEPROM 内参，
保存在 `output/joint_calibration/intrinsics_cache/<group>.json`。预检、预览和采集共用同一个文件，
每次会话记录内参来自缓存还是当次 EEPROM 读取。主机、相机绑定或采集规格变化时会重读 EEPROM。
同一端口换了相机模组或重新写入 EEPROM 时，在下次运行前移走相机组对应的 JSON 文件，
再启动一次以生成新缓存。统一矫正后检测棋盘。原始图像、矫正图像、
曝光时间、对应实测四轴 position、时钟状态、相机映射、内参证据与实际配置保存于：

```text
output/joint_calibration/sessions/<时间-方向-ID>/dataset/
output/joint_calibration/sessions/<时间-方向-ID>/fit/
output/joint_calibration/config/
```

`dataset/raw/images/<sample>/<camera>.png` 是原始图；`dataset/images/` 是校正图。
预览开始监测时读取四路相机各自的曝光时间和模拟增益，切换到手动并回读验证。
SDK 手动模式将 ISP 数字增益固定为 1×。`dataset/camera_exposure.json` 保存各路预览值和手动回读值。
四路回读成功且连续三组新画面完整识别棋盘后才开始运动。手动设置持续到本次采集关流。
真机在每个计划姿态为四路相机各保存一张图像。每路曝光分别与同一段实测停稳反馈对齐。
每路相机从曝光到代码读取原始帧的间隔，以及四路曝光时间差，保存在 `capture_quality` 中作为诊断信息。
每路整流图的相邻内角点间距 P10 须至少为 15 px，内角点距图像边缘须至少为 12 px。
合格图像用整流角点定位原图中的棋盘，在原图上重新检测并保存 `native_pixels`。
每路相机在联合求解中使用对应曝光时刻的实测腰角。
运动等待期间由独立视频流刷新画面，完整角点检测在预览、对齐和采样时执行。
`observations.json` 记录每路的 `corner_quality`，并在每个姿态的 `capture_quality`
中保存曝光时间差、关节角跨度和底盘两路相对本站首帧的角点漂移。站内漂移用于诊断。

真机标定专用的 MoveToPose 配置使用 4 mm 平移和 0.4° 偏航容差，实际加载值保存在
`dataset/station_controller.json`。腰部每个轴在曝光时相对目标的允许误差小于 0.009 rad。
停稳窗口同时核对腰部编码器位置变化、速度 P95 和速度峰值，以容忍位置稳定时的少量速度噪声。
起点对齐出现观测超时时，`dataset/initial_alignment.json` 记录各项拒绝次数和最近一条原因。
腰部轨迹运行时间结束后，每个姿态有 30 秒用于到位、停稳和采图。到期仍无可用样本时，
确认实测停稳后跳过该姿态，以当时的实测腰角为起点走向下一姿态。
腰部停稳后最大误差介于 0.009 rad（含）和 0.018 rad（不含）之间时，在原时间预算内
对超差轴最多补偿一次。补偿量上限为 0.009 rad，并核对 SDK 关节限位。重新停稳后按原目标验收。
`observations.json` 记录补偿指令、每组曝光的最大到位误差及超时姿态的目标角、实测角和逐轴误差。

每站有 5 个备用姿态，启动后生成 `dataset/reserve_plan.json`。本站常规姿态走完后，
仅针对缺失样本按原路径的相邻段倒序补采。备用样本继承所替换样本的拟合集或留出集身份。
备用用完仍有缺口时继续下一站，结束后在 `observations.json` 记录超时和缺失清单。
采满 96 个样本后进入正式求解。控制超时、失去反馈和无法确认安全停稳仍触发停机保护。

控制数据采用实测反馈，里程计只用于换站。每对双目先从同一停稳姿态的图像拟合左右相机的刚性变换，
每组图像各有一个板位。训练图像具备原图角点时采用逐路 Mei 投影，旧数据可用保存的原图
重检角点，也可直接使用整流角点。基线长度由图像求得。双目训练质量合格后，
联合求解以实测双目变换约束相机安装位姿，并估计每个站位的板位和两个腰轴零偏。
`fit/fit_summary.json` 记录两对双目的基线和留出图像双向互投 RMS。
参数含义、坐标与迁移边界见
[迁移说明](docs/JOINT_CALIBRATION_MIGRATION.md)。

采集完成后，联合求解自动生成 `fit/waist_scale_candidates.json`。
候选模型在训练集上拟合四轴比例，并评估头部、底盘或四路整流投影修正。
常规模型均未通过训练验收时，求解器再尝试底盘两路的非对称投影补偿，留出数据用于最终验收。
使用四轴比例或常规投影修正时配置为 schema 2，采用非对称投影修正时为 schema 3。
使用配置时按其中的参考角和投影公式应用修正。

网页在求解后显示训练集与留出集的四目整体和逐路重投影 RMS，以及底盘和头部的双目基线。
验收通过后点击「保存外参」才会导出配置。选择「不保存」时，采集数据和求解记录仍保留在本次会话。

安装本模块后，也可单独重新求解一组已保存的数据：

```bash
../stark_sdk_py/.venv/bin/python -m eno_calibration.solver \
  --dataset output/joint_calibration/sessions/<会话>/dataset \
  --output output/joint_calibration/refit/<会话>
```

## 本机验证与依赖准备

本次的完整物理仿真结果、测试记录和已知限制见
[本机验证报告](docs/LOCAL_VALIDATION.md)。前向完整物理流程已完成 96 个姿态，
留出重投影 RMS 为 0.146 px；前、后向全轨迹光学验证均通过。

```bash
# 无 DDS 控制的全轨迹光学回归：真实 MuJoCo 渲染、检测、拟合与留出验证
bash sim/Head_Chassis_calibration/run.sh --group front --render-only
# 完整 SDK 反馈 / 物理仿真 / 网页相同流程；明确自动启动，仅适用于 simulation
bash sim/Head_Chassis_calibration/run.sh --group front --batch
# 离线回归测试
../stark_sdk_py/.venv/bin/python -m pytest joint_calibration/tests -q
```

光学回归输出在 `output/joint_calibration/optical_validation/`；它不验证真实运动。
普通仿真启动预览后走 SDK 完整动力学控制及曝光采集，不用真值代替测量。

准备 Python 3.11 SDK 环境和 descriptor/dds_msg 依赖按 SDK README 及
`scripts/install.sh` 执行。切换 SDK 或消息版本后须重建配套 SHM/Bridge。
联合标定要求 Python OpenCV 5.x、numpy 和 scipy。仿真另需 MuJoCo 3.3.7，测试另需 pytest。
SDK 环境已包含这些运行依赖时，可直接运行对应入口，也可用 `SDK_PYTHON` 指定 Python 3.11 环境。
准备新环境时，可在完成 SDK 安装后使用
`uv pip install --python ../stark_sdk_py/.venv/bin/python -e './joint_calibration[simulation,test]'` 安装所需依赖。

`feature/odom_estimator` 还需要带 `record_odometry` 的 TLM 客户端，本机使用
`stark_telemetry feature/odom` 的 `d0085339`。旧 master 客户端即使关闭录制也不满足
该 SDK 接口。按 TLM 文档准备匹配的客户端包，再用 SDK 安装器的
`--tlm-prefix <包含client/stark_telemetry的前缀>` 安装 Python/C++ 配套库。
本次仅在本地构建客户端并装入 SDK `.venv`，未更新系统 TLM 服务。

原生库的准备是单独操作，启动脚本不隐式构建：

```bash
bash joint_calibration/tools/build_dependencies.sh
```

需要导航工程文档列出的 Eigen/Qhull/SQLite/json-c/minizip 和原生 OpenCV contrib
开发依赖（独立于 Python 的 opencv-python）。
可传 CMake 参数，例如 `-DCMAKE_PREFIX_PATH=/指定的依赖前缀`。
本机准备的开发依赖在 `../eno-navigation-cpp/build/calibration-dependencies/sysroot/usr`，
TLM 客户端包在 `../stark_sdk_py/.venv/native/calibration-tlm-package/`；它们不依赖 output。
运行产物全部位于 `output/`，`real/` 和 `sim/` 只保存代码与说明。
