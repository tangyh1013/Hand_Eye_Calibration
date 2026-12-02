# 186 前向四目部署

部署目标为 `eno@10.46.106.186`，三个项目均在 `/home/eno/application_ws`。
未同步历史采集数据，未操作 107。此次环境验证不执行机器人运动。

## 相机绑定

2026-12-01 按 SDK `example/real/camera_demo.py` 和 `CameraSet` 目录发现设备，
并实际读取四路 1632×1264 图像，确认头部与底盘均朝向机器人前方。
设备编号仅记录本次发现结果，运行时继续按 SDK 模块名发现，不硬编码 sensor ID。

| 标定逻辑名 | SDK ID | 本次 sensor ID |
|---|---|---|
| chassis_front_left | chassis_left | 4 |
| chassis_front_right | chassis_right | 5 |
| head_front_left | head_forward_left | 0 |
| head_front_right | head_forward_right | 1 |

四路 EEPROM 已实际读取且通过 SDK CRC 校验。头部双目序列号为
`STKBQ260921A002SC000002`，底盘双目为 `STKBQ260921A002SC000037`。
SDK ID 的底盘部分没有朝向标记；参考工程旧配置中的“后向”不适用于本机实物。
当前 `front/hardware.json` 使用上述绑定，`rear/hardware.json` 的底盘双目保留 null，
以免把同一对前向物理相机用于后向轨迹。仿真前后两组不受此硬件绑定限制。

## 分支与依赖

- SDK：`feature/odom_estimator_tyh`，提交 `63bc7262`，包含 EEPROM 接口及里程计分支代码。
- 导航工程：`codex/sync-camera-calibration-107`，初次部署提交 `bb59d191`；回收 186 的运行修正后，本地同步到 `1751eb46`。
- 标定工程：`codex/standalone-joint-calibration`，基础提交 `38ff6ff`，附本次设备绑定更新。
- 该次部署使用 SDK 自身 `.venv/bin/python`（Python 3.11）和 OpenCV 4.12.0.88。当前入口要求 OpenCV 5.x，见[项目说明](../README.md)。
- 配套 TLM 客户端：`feature/odom` 的 `d0085339`，在 Thor 原生编译并通过 SDK 官方安装器安装。
- DDS 消息：`b6e524d7`，使用 SDK `.venv/src/calibration-workspace/dds_msg` 私有依赖目录。
- 原生导航库：在 Thor 构建；C++ OpenCV 使用与现有 Ubuntu 库一致的 4.6.0 开发包。

系统 TLM 服务、原 `/home/eno/application_ws/dds_msg` 和 `stark_telemetry` 工程未修改。
SDK 官方安装使用 `--no-realtime`，保留已有主机实时配置。
构建输出分别位于 SDK `.venv` 和导航工程 `build` / `adapters/sdkpy/build`，不依赖可清理的 `output`。

### 回收运行修正后的依赖

起点对齐由标定工程管理 PnP 重投影阈值和选解检查，复用导航工程的
`pose_candidates`。SDK 还需包含从 186 同步的 DDS 时间戳兼容修改：
当固件只提供 32 位设备 tick 时，使用 DDS publication source timestamp；提供完整
Unix 毫秒时间戳时保留原处理方式。修改位于 `dds_transport.cpp`，更换源码后须重建 DDS bridge。

2026-12-01 回收修正后，本地联合标定离线回归为 152 项通过；这不替代真机外参精度验收。

## 启动

```bash
cd /home/eno/application_ws/Hand_Eye_Calibration
bash real/Head_Chassis_calibration/run.sh --group front --check
bash real/Head_Chassis_calibration/run.sh --group front --web-host 0.0.0.0 --web-port 8088
```

浏览器访问 `http://10.46.106.186:8088`。启动后先预览；网页点击开始才进入底盘与四轴腰部采集流程。
省略 `--group` 时在终端选择前后组；186 当前应选 front。
按参考方案固定 Q12-800-60 标定板，需让四路预览均检测到完整棋盘后再开始。
相机 EEPROM 读取可能需要约一分钟，启动检查期间应等待完成。

采集图片、姿态、内参证据、求解结果等均写入
`/home/eno/application_ws/Hand_Eye_Calibration/output/joint_calibration/`。
部署预检与静态相机探测结果在 `output/deployment/`；这些生成文件不提交 Git。

## 已完成验证

- 本地与 186 的三份工程源码逐文件摘要一致；未把本机虚拟环境或 x86 编译产物用于 Thor。
- 导航依赖在 ARM64 原生构建成功，`data_service_contract` 测试通过。
- SDK 官方安装器的 Python 导入与动态库路径检查通过，`record_odometry` 接口可用。
- 本地及 186 的 EEPROM/真机采集边界回归均为 24 项通过。
- 186 `--group front --check` 的 `preview_ready`、`calibration_ready` 均为 true，无依赖问题。
- 通过只读 DDS 查询确认机型 EnoS1；四路相机均实际输出 1632×1264 图像。
- 实际标定页面进入 `preview`、`fresh=true`；四路 HTTP MJPEG 均能取得有效图像。
  网页预览缩放为 960×744，采集源保持 1632×1264。测试中 `captured=0`，未点击开始或启用遥控。
- 未启动 SDK 运动控制，未验证物理轨迹、停稳精度或本次外参标定精度。

## 原 SDK 保留

原分支 `record_data_tyh` 仍指向 `b689c01a`，原未跟踪的 `libstark_tsc.so` 保持不变。
切换前的完整 SDK（含 `.git`、`.venv`、未提交文件）保存在：

`/home/eno/code_backups/stark_sdk_py_before_joint_calibration_20261201_145053`

此备份未同步到本机。若恢复旧环境，应同时恢复 SDK 与其原 `.venv`，不能只切源码分支。
