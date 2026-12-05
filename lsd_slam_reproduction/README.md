# 官方 LSD-SLAM 复现

在 Windows 上采集单目相机画面，复用 OpenCV 标定结果去畸变，并通过 Docker 运行官方 LSD-SLAM。[运行教程 HTML](run-guide.html) 可在浏览器中离线打开，包含相机设置、两种运行模式、Room 示例和结果检查。

## 1. 安装与构建

安装 Python 3.10 或更新版本，确认 `python.exe` 选择的是你的环境。启动 Docker Desktop，使用 Linux 容器。**从仓库根目录**打开 PowerShell。

```powershell
python.exe --version
python.exe -m pip install -r requirements.txt
docker version
Set-Location .\lsd_slam_reproduction
docker build --platform linux/amd64 -t cv-final-lsd-slam:indigo .
```

首次构建需要联网获取基础镜像和依赖。镜像使用 Ubuntu 14.04 和 ROS Indigo，源码来自 [tum-vision/lsd_slam 固定版本](https://github.com/tum-vision/lsd_slam/tree/d1e6f0e1a027889985d2e6b4c0fe7a90b0c75067)，随附 [GPL-3.0 许可证](upstream/LICENSE)。构建时在容器中修整动态配置脚本的换行和帮助字符串，以兼容 ROS Indigo。

## 2. 选择一种模式

在 `lsd_slam_reproduction` 子目录下运行。默认从仓库根目录读取 `camera.npz`，文件内含 `K`、`dist` 和 `image_size`。把自己的标定文件放到该位置，或用 `--calib` 指定文件。拍摄时沿用标定时相机、分辨率、焦距及裁剪设置。[生成标定参数](../README.md#校验相机参数)

```powershell
# 同时查看去畸变视频和实时点云
python.exe .\live_camera.py --camera 0 --live-map

# 显示去畸变视频，结束后查看导出的点云
python.exe .\live_camera.py --camera 0
```

`--camera 0` 是设备编号示例，请选择标定时的设备。设备打不开时可试 `--backend dshow`。起步时对准有纹理、远近层次明显的静态场景并缓慢横移。实时点云在 SLAM 初始化后逐步出现。聚焦预览窗口，按 **Q** 或 **Esc** 结束采集，等待 PowerShell 报告导出完成。

## 3. 查看结果

默认结果保存在此目录下的 `runs/live-*`。双击 [点云查看器](view-map.html)，再把该次运行的 `pc.ply` 拖入，可旋转、缩放或俯视地图。

| 文件 | 内容 |
| --- | --- |
| `pc.ply` | 半稠密三维点云 |
| `trajectory.csv` | 相机位姿序列 |
| `map.bag` | ROS 关键帧、位姿图等建图消息 |
| `camera.log`、`slam.log`、`viewer.log` | 相机桥接、跟踪、查看器的日志 |

单目轨迹和点云采用相对尺度。标定文件、采集素材和运行结果保留在本机。

## 4. 用官方 Room 序列试跑

从 [TUM Room 示例](https://webshare.cvg.cit.tum.de/g/lsd/LSD_room.bag.zip) 下载并解压，把 `LSD_room.bag` 放到本目录下的 `data`。该序列自带已校正画面和相机内参。完成镜像构建后，在 `lsd_slam_reproduction` 下运行。

```powershell
$inputDir = (Resolve-Path -LiteralPath 'data').Path
$outputDir = Join-Path (Get-Location).Path ("runs/room-" + (Get-Date -Format 'yyyyMMdd-HHmmss-fff'))
New-Item -ItemType Directory -Path $outputDir | Out-Null
docker run --rm --platform linux/amd64 --network none --mount "type=bind,source=$inputDir,target=/data,readonly" --mount "type=bind,source=$outputDir,target=/results" cv-final-lsd-slam:indigo
```

完成后从 `runs/room-*` 打开点云。若运行中断，先查看该次运行的日志。
