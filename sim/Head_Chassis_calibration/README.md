# 联合外参仿真入口

```bash
# 在 Hand_Eye_Calibration 根目录，启动整机与四路相机网页
# 本机 RTX 4090 需显式选择 NVIDIA EGL，避免落到 llvmpipe 软件渲染
export __EGL_VENDOR_LIBRARY_FILENAMES=/usr/share/glvnd/egl_vendor.d/10_nvidia.json
bash sim/Head_Chassis_calibration/run.sh --group front
# 后向
bash sim/Head_Chassis_calibration/run.sh --group rear
# 全部 96 姿态的光学回归（无运动控制）
bash sim/Head_Chassis_calibration/run.sh --group front --render-only
# 完整物理仿真自动采集和求解
bash sim/Head_Chassis_calibration/run.sh --group front --batch
# 后向几何，逐路使用前向实拍的原始 Mei 内参
bash sim/Head_Chassis_calibration/run.sh --group rear --batch \
  --front-intrinsics /absolute/path/to/front/dataset/factory_intrinsics.json
# 查看本次物理仿真的基线恢复和留出误差
"${SDK_PYTHON:-../stark_sdk_py/.venv/bin/python}" \
  -m eno_calibration.adapters.simulation.evaluation \
  --group rear --session /absolute/path/to/simulation/session
```

新流程在 `joint_calibration/`，从同级 SDK 加载完整模型；无需缺失的旧 MJB 压缩包。
预览模型在 output 中生成，坐标链从实际模型提取。采集调用参考工程的
SDK 物理仿真，使用实测关节反馈、曝光时间和同一套 MoveToPose 换站控制。
光学回归单独标记 `physics_stepped=false`，不能代替物理及真机验收。
物理验证要求两对基线都落在 60 mm ±0.5 mm 内，且每路联合重投影和每对双向互投
的留出 RMS 均小于 1 px。报告写入会话中的 `fit/simulation_validation.json`。

板 Q12-800-60，竖直固定，下边缘着地。每侧 12 站/96 个四轴腰姿；采集原图
1632×1264，检测在 2048×1264 的校正画布进行，原始 FOV 不变。
CAD 外壳没有镜头孔，传感器渲染沿用参考隐藏外壳策略，整机总览显示外壳；
图像不能用于判断真实机械遮挡。

输出均在 `output/joint_calibration/`。详见[工程 README](../../README.md)。
本目录旧 `view` / `front_sim` 是历史 SW1 V2 运动学预览工具，仍保留，
但不是本次迁移的 SDK 物理控制流程，旧工具结果不能用作新流程验收。
