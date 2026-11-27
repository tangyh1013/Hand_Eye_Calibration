# 相机标定真机入口

| 目录 | 用途 |
| --- | --- |
| [Head_calibration](Head_calibration/README.md) | 头部相机观察右手小板：双臂先回 pose2，随后左臂保持、右臂标定，每点停留 2 秒 |
| [Wrist_calibration](Wrist_calibration/README.md) | 腕部相机观察固定大板，双臂轨迹 |
| [common](common/README.md) | 两套任务共用的运动执行、反馈保护、计时、日志和 IMU 读取 |

仿真分别位于 `../sim/Head_calibration/` 和 `../sim/Wrist_calibration/`。目录迁移保留既有轨迹与采集记录；历史运行快照中的原路径和哈希不改写。

所有真机运行、离线回放、相机探测生成的图片、反馈数据、配置快照、日志和覆盖率图，默认写入工程根目录的 `output/real/Head_calibration/<run>/` 或 `output/real/Wrist_calibration/<run>/`。每次运行创建独立目录，终端 `[output]` 显示绝对路径；`--output` 仍可显式指定新的目录。

仿真轨迹、场景、图片、掩码和截图统一位于 `output/sim/<Head_calibration或Wrist_calibration>/artifacts/`，`real/` 和 `sim/` 保留执行代码及固定配置。保留 sim 的 `artifacts` 子层是为了维持已保存轨迹中的图片相对路径。历史真机运行记录原样移动，内部记录的采集时绝对路径不改写；图像与反馈文件本身保持不变。

122 宿主机中的默认头部采集目录为 `/home/eno/application_ws/Hand_Eye_Calibration/output/real/Head_calibration/<run>/`；Docker 中同一目录为 `/root/application_ws/Hand_Eye_Calibration/output/real/Head_calibration/<run>/`。启动命令保持不变：

```bash
docker exec -it stark-sdk-py-dev-1 \
  python /root/application_ws/Hand_Eye_Calibration/real/Head_calibration/head_extrinsic_capture.py \
  eth0 --execute --speed 1.0
```

真机使用的四套固定轨迹及必要场景、对齐参数已独立保存在工程根目录 `plans/`，通过 `common/paths.py` 指定默认路径。`output/` 仅用于运行产物；在没有任务运行时可清空整个 `output/`，不影响下一次真机启动。原始图像删除后无法继续用于离线标定。仿真图片和覆盖率缓存删除后需要重新生成。
