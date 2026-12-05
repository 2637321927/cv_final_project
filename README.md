# 单目半稠密 SLAM

使用一台摄像头实时估计位姿和重建半稠密三维点云。预览窗口左侧是校正后的实时画面和跟踪特征，右侧是可旋转的三维点云与相机轨迹。演示输入是现场摄像头。

## 官方 LSD-SLAM 复现

`lsd_slam_reproduction/` 提供基于 Docker 的官方 LSD-SLAM 复现。相机入口支持去畸变预览和 `--live-map` 实时点云模式。[运行教程 HTML](lsd_slam_reproduction/run-guide.html) · [复现 README](lsd_slam_reproduction/README.md)

## 安装

在终端激活你自己的 Conda 环境，然后在项目目录中运行。建议使用 Python 3.10 或更新版本，安装带窗口支持的 OpenCV。

```powershell
python.exe -m pip install -r requirements.txt
```

## 校验相机参数

将自己相机的 `camera.npz` 放到仓库根目录，或按下文生成。使用同一台相机、同一采集分辨率、相同的对焦和变焦设置时，可以复用标定文件。先用前后对比窗口检查直线边缘和摄像头编号。按 **Q** 或 **Esc** 退出。

```powershell
python.exe preview_undistorted_camera.py --calib camera.npz --camera 0
```

换相机或改变采集模式时重新标定。把棋盘格贴平，保留一圈白边，拍摄约 15–30 张完整清晰的照片，覆盖画面中央、四边和四角，改变倾角和距离。把照片放在 `calibration_images`。脚本至少需要 10 张识别成功的图像。下面以横向 6 列、纵向 9 行方格为例，对应 5 列 × 8 行内角点，请按手头棋盘格调整。

```powershell
python.exe calibrate_camera.py --images calibration_images --cols 5 --rows 8 --out camera.npz
```

## 实时演示

```powershell
python.exe live_slam.py --calib camera.npz --camera 0
```

1. 先把相机对准书架、桌边或门口这类有纹理、深浅不同的静态场景，慢慢横移。初始化时保持足够的画面重叠。
2. 状态显示 `Tracking` 后继续慢走，让系统获取更多有平移的关键帧。初始阶段先出现轨迹，积累到可用的多视角后右侧会逐步长出半稠密点云。
3. 按 **A/D/W/S** 旋转三维视图，按 **+/-** 缩放，按 **Q/Esc** 或关闭窗口结束。无窗口模式使用 **Ctrl+C** 或 `--max-seconds`。退出后自动保存数据。

如果选错设备，可以把 `--camera` 换成实际编号。Windows 下设备打开失败或协商的分辨率不符时，可以试 DirectShow，仍以相机实际输出的采集模式为准。

```powershell
python.exe live_slam.py --calib camera.npz --camera 1 --backend dshow
```

程序用标定分辨率读取摄像头，再把校正后的图像缩放到以配置为准的处理尺寸，内参同步换算。若设备的**实际采集尺寸**与标定文件不同，程序会报出两者，方便检查设备设置或重新标定。

## 现场测试安排

| 目标 | 现场怎么做 | 证据 |
|---|---|---|
| 室内实时定位与重建 | 在桌椅、书架旁缓慢横移，再沿短路线走动。留出观察物体侧面的空间。 | 窗口中轨迹持续更新、点云有可辨认的结构。保存帧率、跟踪状态和点云。 |
| 室外和明暗变化 | 沿有纹理的近处建筑或墙体移动，分别测正常照明、明暗过渡和低纹理段。 | 对照跟踪丢失帧数、处理延迟、建图更新数及恢复情况。 |
| 回环与全局 BA | 从有辨识度的区域出发，走一圈后以接近起始的视角回来。路线需产生足够多的关键帧。 | 查看回环报告的验证观测数、误差和关键帧距离，再与关闭回环的测试对照。 |
| 嵌入式实时性能 | 在实际的 ARM Linux 设备或其他嵌入式电脑上接摄像头，用低负载配置分别跑室内和室外路线。 | 保存处理 FPS、P95 处理时间、跟踪率、建图更新数，并用设备的进程监视器记录峰值内存。 |

初始化和建图依赖相机平移带来的视差。原地转动、大片白墙、天空、反光表面或快速运动时，可用深度点会减少。显示 `Tracking lost` 时慢下来，回到刚才看过的区域重新定位，再继续走。算法采用单目自行确定的地图单位，轨迹和点云共享比例。

回环默认开启。做对照实验时，用相同路线、相同配置和不同的输出目录运行。自动回环先搜索时间上较远的关键帧，再做几何验证，因此短距离测试可能不会触发。回环报告里的关键帧距离衡量闭合情况，带真实尺度的轨迹误差需另有参考轨迹。

```powershell
python.exe live_slam.py --calib camera.npz --camera 0 --out runs/loop_enabled
python.exe live_slam.py --calib camera.npz --camera 0 --no-loop --out runs/loop_disabled
```

低负载配置会减少处理分辨率、特征数和深度搜索量。使用带窗口的方式展示点云，使用无窗口方式单独测处理性能。ARM Linux 可选择 `v4l2` 后端，实际解释器若名为 `python3`，把命令开头的 `python.exe` 换成该解释器名称。

```powershell
python.exe live_slam.py --calib camera.npz --camera 0 --profile embedded
python.exe live_slam.py --calib camera.npz --camera 0 --profile embedded --headless --max-seconds 60
```

## 输出文件

默认每次运行生成一个新的 `runs` 子目录。用 `--out` 指定目录时，使用一个尚未创建的路径。

| 文件 | 内容 |
|---|---|
| `summary.json` | 分辨率、处理 FPS、P95 单帧处理耗时、跟踪率和建图次数。 |
| `frames.csv` | 每帧时间戳、跟踪状态、内点数和处理耗时。 |
| `trajectory.json` | 跟踪成功的相机位姿，旋转和平移以 `T_world_from_camera` 表示。 |
| `semi_dense_map.ply` | 彩色半稠密三维点云，可用点云软件打开。 |
| `loop_closures.json` | 已应用的回环和全局 BA 结果，包含优化前后的误差。 |

## 代码入口与算法

| 文件 | 作用 |
|---|---|
| `live_slam.py`、`slam_viewer.py` | 摄像头入口、后台任务、交互窗口和输出。 |
| `slam_tracking.py` | ORB 匹配、两帧初始化、光流与 PnP 跟踪、稀疏局部地图和重定位。 |
| `semi_dense_map.py` | 梯度像素采样、沿极线搜索、双视角一致性检查和点云融合。 |
| `slam_optimization.py` | 几何回环验证，全局 BA 同时优化关键帧位姿和稀疏地图点。优化后用保存的像素对应重新三角化半稠密点云。 |
| `calibrate_camera.py`、`preview_undistorted_camera.py`、`monocular_pose.py` | 相机标定、去畸变对照和原有的三帧调试入口。 |

点云用高梯度像素恢复，纹理清楚的轮廓和区域更容易得到深度。运行中以短时、可重复的室内实验建立基线，再用同一设置对照室外和嵌入式设备。
