# 头部相机 EEPROM 内参验证

从 `feature/camera_eeprom` SDK 读取左右前置头部相机的出厂参数，验证已保存的原生图片。
不重新拟合内参，也不求机器人外参。读取 EEPROM 不启动视频采集，不连接机器人控制接口。

## 方法与适用范围

- SDK 接口：`CameraSet.load_argus_calibrations()` 和 `CameraSet.frame_calibrations()`。
  使用采集清单里的 sensor 映射，并保存通过 SDK CRC 校验的 EEPROM 原始字节。
- 当前 EEPROM 模型为 **Mei / unified omnidirectional**：`K`、`xi`、`D=[k1,k2,p1,p2]`。
  不能把这些数值直接当成普通针孔内参或 `cv2.fisheye` 的四个径向畸变系数。
  `k3/k5/k6` 为当前 SDK 的预留字段；遇到非零值会停止，要求先核对模型定义。
- 使用 Q12-100-6 的 11×8 个内角点、6 mm 格宽。每张原图核对 SHA256 和分辨率，
  重新用 OpenCV SB 检测完整角点；不依赖此前保存的检测结果。
- 固定 EEPROM 内参，仅估计每张图中标定板的 6 自由度位姿。先求两组 IPPE 初值，
  再按原生像素上的 Mei 重投影残差优化位姿。当前初始化要求角点在相机前半球。
- 全角点 RMS 使用 88 个角点求位姿和残差。另外用交错分布的 44 个角点求位姿，
  在未参与该次位姿估计的另外 44 个角点上计算留出误差。
  采集时标记的 `fit` / `validation` 两组也分别统计；两组都不参与内参拟合。
- 像素 RMS 定义为 `sqrt(mean(du²+dv²))`，不是单坐标轴 RMS。
  不按误差删除图片或角点。未检测到完整棋盘和位姿求解失败的图片单独列出。
- 这是已观测区域的几何一致性验证。每幅图的位姿仍由图像估计；小板的局部位姿可能
  吸收部分内参误差，因此低残差不能证明全视场精度、绝对三维精度或 ISP 状态。
  `all_corner_hull_union_percent` 统计所有成功图的内角点凸包并集；`fit_...` 只统计原 fit 组。

投影公式核对来源：[OpenCV omnidir 文档](https://docs.opencv.org/4.x/d3/ddc/group__ccalib.html)、
[OpenCV omnidir.cpp 实现](https://github.com/opencv/opencv_contrib/blob/4.x/modules/ccalib/src/omnidir.cpp)。
当前环境没有 `cv2.omnidir`，因此 `mei.py` 实现同一投影及逆投影，使用 NumPy/SciPy 求位姿。

## 在 122 上运行

当前容器为 `stark-sdk-py-dev-1`，容器内工程路径是 `/root/application_ws/Hand_Eye_Calibration`，
对应宿主机 `/home/eno/application_ws/Hand_Eye_Calibration`。使用容器的 `python`。

读取 EEPROM 并验证本次数据：

```bash
docker exec -e OPENBLAS_NUM_THREADS=1 \
  -w /root/application_ws/Hand_Eye_Calibration \
  stark-sdk-py-dev-1 python \
  /root/application_ws/Hand_Eye_Calibration/Offline_calibration/verify_intrinsics/verify.py \
  --dataset /root/application_ws/Hand_Eye_Calibration/output/real/Head_calibration/head_extrinsic_right_real_20261127T070813_107792Z \
  --read-eeprom --workers 4
```

完全离线复验时，把 `--read-eeprom` 换为已有 `intrinsics.json` 的路径：

```bash
--intrinsics /root/application_ws/Hand_Eye_Calibration/output/Offline_calibration/verify_intrinsics/head_20261127T070813_factory/intrinsics.json
```

JSON 旁需保留两个 `*_eeprom.bin`，程序会核对原始字节的 SHA256。
仅导出内参可运行 `read_eeprom.py --dataset ... --output ...`。
两种入口都要求新的输出目录，避免覆盖上一份结果。

## 输出文件

默认保存至 `output/Offline_calibration/verify_intrinsics/head_<UTC时间>/`，
可用 `--output` 指定新目录。原始采集目录不修改。

| 文件 | 内容 |
|---|---|
| `intrinsics.json`、`*_eeprom.bin` | 精确 K/D/xi、原始及适配分辨率参数、SDK 版本、设备映射、CRC/SHA256 证据 |
| `summary.json` | 左右相机总体及 fit/validation 分组统计、检测失败 ID、覆盖率、输入和源码哈希 |
| `per_image.csv` | 每张图片的检测状态、位姿有效性、全角点和留出角点 RMS |
| `per_image.jsonl` | 全部检测像素、预测像素、逐点误差、板到相机 rvec/tvec；平移单位 m |
| `report.md` | 中文验证报告与准确内参 |
| `verification_summary.png` | 空间残差分布和逐图误差曲线 |
| `overlay_median.png`、`overlay_worst.png` | 各相机按留出 RMS 选中位和最差图片：原图、角点叠加、透视去畸变预览 |
| `not_evaluated.png` | 未能评价的所有图片缩略图，有失败时生成 |
| `*_undistorted_preview.png`、`*_preview_K.txt` | 110° HFOV 虚拟针孔预览和对应的新 K；仅预览，视场会裁窄 |

黄色残差箭头在图中放大 20 倍便于辨认；所有统计仍是未放大的原生像素误差。
EEPROM 中的 `rms_mean/rms_max` 来自出厂标定，不能当成本次数据的验证误差。

## 依赖与数值检查

需要 NumPy、SciPy、OpenCV、Matplotlib；读取硬件时另需带 EEPROM 接口的 `stark_sdk_py`。
已在 OpenCV 5.0.0 环境运行，逆畸变兼容 OpenCV 4 的 `undistortPointsIter` 接口。

```bash
cd /home/tang/Project/Hand_Eye_Calibration
/home/tang/Project/Stark/stark_sdk_py/.venv/bin/python \
  -m unittest Offline_calibration.verify_intrinsics.test_mei -v
```

检查包括与独立 OpenCV 针孔极限的对照、广角方向逆投影、已知位姿恢复、
留出角点不进入位姿拟合以及错误模型拒绝；测试不使用硬件。
