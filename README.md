# 自实现单目定位 · 三帧原型

程序从前两帧的 ORB 匹配初始化稀疏地图，再用地图点与第三帧的 2D 观测做 PnP 定位。第一帧建立世界坐标系，初始化基线长度为 1 个地图单位。三帧位姿和点云共享这个尺度。

## 安装

在脚本和 `requirements.txt` 所在目录打开 PowerShell。本机已有可用的 Anaconda、OpenCV 和 NumPy。可直接把下方运行命令开头的 `.\.venv\Scripts\python.exe` 换成 `& 'D:\anaconda3\python.exe' -B`。

如果换到其他电脑，使用 Python 3.10 或更新版本创建环境。

```powershell
py -3 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
```

## 标定相机

用同一台相机在后续拍摄使用的分辨率下，拍摄约 15–20 张棋盘格照片。让棋盘格倾斜、远近有变化，并覆盖画面中央和四周。把照片放进 `calibration_images`，保持对焦和变焦设置一致。`--cols` 和 `--rows` 填棋盘格**内角点**数量，下面的示例适用 10×7 格的棋盘。

```powershell
.\.venv\Scripts\python.exe calibrate_camera.py --images calibration_images --cols 9 --rows 6 --out camera.npz
```

标定文件包含 `K`、`dist`、`image_size`，其中 `image_size` 的顺序为宽、高。已有可靠内参时，也可以直接提供包含这些字段的 `.npz` 文件。

## 运行三帧定位

用已标定的相机缓慢横移拍摄。选三张按时间排序且有共同物体的图，场景最好包括远近不同的物体，例如桌边和书架。前两帧需要有可见的平移视差，第三帧仍需看到一部分已有特征。

```powershell
.\.venv\Scripts\python.exe monocular_pose.py --calib camera.npz --images frame1.png frame2.png frame3.png --out result
```

也可以直接从视频里读取指定帧。`--frames` 后是从 0 开始的帧号，数字需要按实际画面调整。

```powershell
.\.venv\Scripts\python.exe monocular_pose.py --calib camera.npz --video scene.mp4 --frames 0 8 14 --out result
```

| 输出 | 怎么看 |
|---|---|
| `result/poses.json` | 三帧的 `T_world_from_camera`。矩阵最后一列的前三个值是相机在地图坐标系中的位置。文件也包含地图点数、第三帧内点数和以像素为单位的重投影误差。 |
| `result/sparse_map.ply` | 前两帧生成的彩色稀疏点云，可以用 CloudCompare 打开。 |
| `result/reprojection.png` | 第三帧上绿色圆圈是实际观测位置，橙色十字是 3D 点的重投影位置。两者应接近。 |

如果初始化提示视差不足，可以把前两帧挑得更开一点，同时保留大块重叠区域。如果第三帧内点不足，可以换成与第二帧更接近、运动模糊更少的画面。
