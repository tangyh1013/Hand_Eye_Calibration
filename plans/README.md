# 真机执行输入

本目录保存真机启动必需的已验证轨迹、场景和对齐参数，不属于运行输出。
`manifest.json` 记录各文件 SHA256；这些文件从已验证的仿真产物原样复制，关节目标、速度、停留时间及限位保持不变。

| 目录 | 真机入口 | 拍照点数 |
| --- | --- | ---: |
| `Head_calibration/head_extrinsic_right_20261126/` | `real/Head_calibration/head_extrinsic_capture.py` | 72 |
| `Head_calibration/head_right_motion_j6_22_replanned_20261126/` | `real/Head_calibration/head_camera_sim_to_real.py` | 117 |
| `Wrist_calibration/wrist_extrinsic_20261126/` | `real/Wrist_calibration/wrist_extrinsic_capture.py` | 96 |
| `Wrist_calibration/calibration_motion/` | `real/Wrist_calibration/sim_to_real.py` | 108 |

真机默认从这里读取输入，将本次图片、反馈、日志和覆盖率保存到工程根目录的 `output/real/`。
没有任务运行时可以清空整个 `output/`，下次真机启动会自动创建新的输出目录。
清理时保留 `plans/`、`real/`、`sim/` 代码和固定配置。

这里不保存仿真截图或图像掩码。仿真渲染产物仍在 `output/sim/`，删除后需要重新生成。
重新规划后，应完成几何、碰撞和限位验证，再更新这里的执行输入；运行时仍执行原有严格预检。
