# Hand Eye Calibration

标定方案见 [tasks/plan.md](tasks/plan.md)。仿真与真机入口分开存放：

```text
scripts/
  sim/   # MuJoCo 查看、动作演示、候选轨迹导出
  real/  # SDK 双臂注册、单臂标定回放、反馈检查
```

真机使用说明见 [scripts/real/README.md](scripts/real/README.md)。真机入口默认只做离线检查；
实际执行复用 `stark_eno_test/durability/common/_hardware.py` 的驱动与 Hold 交接检查。
当前只完成离线验证，没有连接或驱动机器人。

## MuJoCo 查看器

使用已有 SDK 虚拟环境（Python 3.11、MuJoCo 3.3.7），无需安装或修改 SDK：

```bash
cd /home/tang/Project/Hand_Eye_Calibration
/home/tang/Project/Stark/stark_sdk_py/.venv/bin/python scripts/sim/view_urdf_mujoco.py
```

默认加载 SDK 中的 `scout_w1_0603_with_cameras.urdf`。使用 `--urdf /absolute/path/model.urdf`
可指定另一份模型。相对网格路径按 URDF 所在目录解析；`package://` 路径通过祖先目录中的
`package.xml` 解析，包名必须匹配。

- 鼠标左键拖动旋转，右键拖动平移，滚轮缩放；查看器 Help 面板可查看完整快捷键。
- 展开右侧 **Joint** 面板，使用关节滑条调整机械臂、腰部和手指姿态。
- 初始关节角为零，因此该模型的腰部呈折叠状态，并非实机反馈姿态。
- 显示 `body_face`、`left_camera_link`、`right_camera_link` 三组坐标轴：X 红、Y 绿、Z 蓝。
  可在 Rendering / Site groups 中切换 group 3。相机坐标轴来自 URDF，未假定为 optical frame。
- 关闭窗口退出。程序只读模型，不初始化 SDK 控制器或连接机器人。

这是**固定底座的运动学查看器**：保留原始视觉网格、关节轴、关节限位和固定坐标系，
通过 `mj_forward` 更新姿态，不调用 `mj_step`。为避免重复表面，预览副本省略 collision
几何并关闭接触；地面只是视觉参考。此工具不用于验证碰撞、重力、惯量或控制器稳定性。
SDK 原始 URDF 和网格均不修改。模型的 89 个 URDF joint 中，67 个为活动关节；
MuJoCo 保留 90 个机器人 body，固定 joint 体现在 body 变换中。

没有桌面时，可以检查加载或生成离屏截图：

```bash
/home/tang/Project/Stark/stark_sdk_py/.venv/bin/python scripts/sim/view_urdf_mujoco.py --check
MUJOCO_GL=egl /home/tang/Project/Stark/stark_sdk_py/.venv/bin/python scripts/sim/view_urdf_mujoco.py \
  --screenshot artifacts/urdf_preview/mujoco.png
```

打开原生窗口需要可访问的 X11 / Wayland 显示服务；在限制桌面访问的沙箱或无显示转发的
SSH 会话中，使用离屏模式。`MUJOCO_GL` 需要在 Python 启动前设置。

## 双腕手眼标定轨迹示意

```bash
/home/tang/Project/Stark/stark_sdk_py/.venv/bin/python scripts/sim/preview_calibration_motion.py
```

在场景副本中移除两只灵巧手，添加内侧安装、向前观察的假想腕部相机和 800×600 mm
固定棋盘格；先左臂后右臂各演示 25 个停点。空格暂停/继续，R 从头重播，100 秒后停在
最后一个姿态。显示的采样点与视锥分别为左蓝、右橙。

详细的摆板距离、姿态分组、参数假设和验证边界见 [摆板与轨迹说明](tasks/board_and_motion.md)。
这是运动学演示，不是可执行的实机轨迹。

```bash
# 不打开窗口，求解并检查所有采样点
/home/tang/Project/Stark/stark_sdk_py/.venv/bin/python scripts/sim/preview_calibration_motion.py --check
# 生成 25 秒、4 倍速视频：整机视角 + 当前腕部相机视角
MUJOCO_GL=egl /home/tang/Project/Stark/stark_sdk_py/.venv/bin/python scripts/sim/preview_calibration_motion.py --render
```

默认输出在 `artifacts/calibration_motion/`，可用 `--output` 指定目录。

## 验证与代码规范

```bash
/home/tang/Project/Stark/stark_sdk_py/.venv/bin/python -m pytest -q
ruff check scripts tests
ruff format --check scripts tests
```

测试用 SDK 环境中的 Pinocchio 对同一 URDF 做独立正运动学计算，比较三组机械臂姿态下
躯干、两腕和两相机的位姿，同时验证固定坐标系保留、源文件不变和缺失网格报错。
Ruff 使用 `pyproject.toml` 中的 Python 3.11 规则；新增代码保留类型标注、文档字符串、
日志与 `main()` 入口。
