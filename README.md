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
省略 `--group` 会在终端选择 front/rear。程序不会在打开网页时自动开始标定运动；
可选遥控也必须由用户在界面启用。

`real/Head_Chassis_calibration/head_chassis_sim_to_real.py` 转入同一个新入口，使用
`--group front --check` 等参数。旧的 `eth0 --execute --speed` 参数不再用于此入口。
网卡配置在 `joint_calibration/configs/<group>/hardware.json`，默认 `eth0`。

**前向底盘物理通道尚未绑定。** 参考工程及当前 SDK 的 `chassis_left/right` 是后向，
不能替代 `chassis_front_left/right`。这两个 null 配置会明确阻止前向真机运行；需要
在设备 SDK 提供前向相机 ID 后填写真实绑定。后向已有四路 SDK ID，仍须在实际机器
通过相机库、EEPROM、模型和控制依赖检查。本机测试不会连接 107。

## 数据与算法

每侧 12 个底盘站位 × 8 个四轴腰部姿态，共 96 次四相机曝光、384 张图，
72 个姿态用于拟合、24 个留出验证。板为 Q12-800-60，800×600 mm，60 mm 格宽，
11×8 内角点，竖直固定、下边缘着地。底盘和四轴腰部均按参考方案运动。
这不是之前“固定底盘、只动腰”的旧流程。

采集使用原生 1632×1264、30 Hz。真机启动通过 SDK 读取每路 EEPROM 内参
（含 CRC 检验、序列号、Mei xi/K/D），统一矫正后检测棋盘。原始图像、矫正图像、
曝光时间、对应实测四轴 position、时钟状态、相机映射、内参证据与实际配置保存于：

```text
output/joint_calibration/sessions/<时间-方向-ID>/dataset/
output/joint_calibration/sessions/<时间-方向-ID>/fit/
output/joint_calibration/config/
```

`dataset/raw/images/<sample>/<camera>.png` 是原始图；`dataset/images/` 是校正图。
控制数据采用实测反馈，里程计只用于换站；求解器分别估计每个站位的板位，
联合估计四个相机安装外参及可观测的两个腰轴零偏。参数含义、坐标与迁移边界见
[迁移说明](docs/JOINT_CALIBRATION_MIGRATION.md)。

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
本项目还需要 OpenCV 4.x（测试版本 4.12.0.88）、MuJoCo 3.3.7、numpy、scipy、pytest；
可用 `uv pip install --python ../stark_sdk_py/.venv/bin/python -e './joint_calibration[simulation,test]'`
安装。OpenCV 5 移除了参考渲染使用的旧接口，不能直接替换。
务必先安装 SDK，再安装本项目依赖；重新运行 SDK 安装器后，应重新执行上述
`uv pip install`，使其恢复标定所需的 OpenCV 4.x 约束。入口会检查版本。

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
