"""Preview a rectified Windows camera and feed it to official LSD-SLAM."""

import argparse
from datetime import datetime
from pathlib import Path
import socket
import struct
import subprocess
import sys
from threading import Thread
import time
from uuid import uuid4

import cv2 as cv
import numpy as np


ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT.parent))
from preview_undistorted_camera import load_calibration


WINDOW = "LSD-SLAM | Undistorted camera | Q or Esc to quit"
MAP_WINDOW = "LSD-SLAM | Live point cloud | Q or Esc to quit"
CALIBRATION = struct.Struct("!II9d")
TIMESTAMP = struct.Struct("!d")
JPEG_LENGTH = struct.Struct("!I")


class LiveMap:
    """Decode viewer frames in the background and retain the newest frame."""

    def __init__(self, connection):
        self.connection = connection
        self.image = None
        self.count = 0
        self.thread = Thread(target=self.receive, daemon=True)
        self.thread.start()

    def receive(self):
        try:
            with self.connection.makefile("rb") as stream:
                while True:
                    length = stream.read(JPEG_LENGTH.size)
                    if not length:
                        return
                    (size,) = JPEG_LENGTH.unpack(length)
                    if not 0 < size <= 4 * 1024 * 1024:
                        raise ValueError("实时点云预览帧长度无效")
                    jpeg = stream.read(size)
                    if len(jpeg) != size:
                        raise ValueError("实时点云预览帧不完整")
                    image = cv.imdecode(np.frombuffer(jpeg, dtype=np.uint8), cv.IMREAD_COLOR)
                    if image is None:
                        raise ValueError("无法解码实时点云预览帧")
                    self.image = image
                    self.count += 1
        except (OSError, ValueError, struct.error, cv.error) as error:
            print(f"实时点云窗口的连接已中断：{error}", file=sys.stderr, flush=True)

    def finish(self):
        self.thread.join(3)
        print(f"实时点云窗口已接收 {self.count} 帧", flush=True)


def rectification(K, dist, size):
    width, height = size
    scale = min(1.0, 640 / width, 480 / height)
    scaled_width, scaled_height = round(width * scale), round(height * scale)
    # Align the image for the official tracker's multi-level pyramid.
    target = (scaled_width // 32 * 32, scaled_height // 32 * 32)
    if min(target) < 32:
        raise ValueError("送入 LSD-SLAM 的画面尺寸过小")
    new_K, _ = cv.getOptimalNewCameraMatrix(
        K, dist, size, 0, (scaled_width, scaled_height)
    )
    new_K[0, 2] -= (scaled_width - target[0]) // 2
    new_K[1, 2] -= (scaled_height - target[1]) // 2
    maps = cv.initUndistortRectifyMap(K, dist, None, new_K, target, cv.CV_16SC2)
    return maps, new_K, target


def open_bridge(process, port):
    deadline = time.monotonic() + 60
    while time.monotonic() < deadline and process.poll() is None:
        try:
            connection = socket.create_connection(("127.0.0.1", port), timeout=1)
            try:
                if connection.recv(1) == b"\x01":
                    connection.settimeout(10)
                    return connection
            except OSError:
                pass
            connection.close()
        except OSError:
            pass
        time.sleep(0.25)
    raise RuntimeError("ROS 相机接收端启动失败，请检查 Docker 输出和运行目录里的日志")


def stream_frames(connection, capture, frame, size, maps, args, live_map):
    fps = capture.get(cv.CAP_PROP_FPS) if args.video else 0
    start = time.monotonic()
    count = 0
    shown_map = None
    if live_map is not None and not args.headless:
        placeholder = np.full((600, 960, 3), 28, dtype=np.uint8)
        cv.putText(placeholder, "Waiting for the SLAM viewer", (45, 76),
                   cv.FONT_HERSHEY_SIMPLEX, 0.85, (220, 235, 245), 2, cv.LINE_AA)
        cv.imshow(MAP_WINDOW, placeholder)
    while frame is not None:
        if frame.shape[1::-1] != size:
            width, height = size
            raise ValueError(
                f"实际画面是 {frame.shape[1]}×{frame.shape[0]}，"
                f"请使用标定时的 {width}×{height} 模式"
            )
        if fps > 0:
            time.sleep(max(0, start + count / fps - time.monotonic()))
        corrected = cv.remap(frame, *maps, cv.INTER_LINEAR)
        gray = cv.cvtColor(corrected, cv.COLOR_BGR2GRAY)
        connection.sendall(TIMESTAMP.pack(time.time()) + gray.tobytes())
        count += 1
        if not args.headless:
            cv.imshow(WINDOW, corrected)
            if live_map is not None:
                latest = live_map.image
                if latest is not None and latest is not shown_map:
                    cv.imshow(MAP_WINDOW, latest)
                    shown_map = latest
            if cv.waitKey(1) & 0xFF in (ord("q"), ord("Q"), 27):
                break
            windows = (WINDOW, MAP_WINDOW) if live_map is not None else (WINDOW,)
            if any(cv.getWindowProperty(title, cv.WND_PROP_VISIBLE) < 1 for title in windows):
                break
        if args.seconds is not None and time.monotonic() - start >= args.seconds:
            break
        ok, frame = capture.read()
        if not ok:
            if not args.video:
                raise RuntimeError("相机中断，无法继续读取实时画面")
            break
    print(f"已发送 {count} 帧", flush=True)


def run(args):
    K, dist, size = load_calibration(args.calib)
    maps, new_K, target = rectification(K, dist, size)
    backend = {"auto": cv.CAP_ANY, "dshow": cv.CAP_DSHOW, "msmf": cv.CAP_MSMF}[args.backend]
    capture = cv.VideoCapture(str(args.video)) if args.video else cv.VideoCapture(args.camera, backend)
    process = None
    name = "lsd-camera-" + uuid4().hex[:10]
    try:
        if not capture.isOpened():
            raise RuntimeError("无法打开画面源，请检查相机编号、连接、占用和访问权限")
        if not args.video:
            capture.set(cv.CAP_PROP_FRAME_WIDTH, size[0])
            capture.set(cv.CAP_PROP_FRAME_HEIGHT, size[1])
        ok, frame = capture.read()
        if not ok:
            raise RuntimeError("画面源未返回第一帧")
        if frame.shape[1::-1] != size:
            raise ValueError(f"实际画面尺寸 {frame.shape[1::-1]} 与标定尺寸 {size} 不一致")

        output = (args.out or ROOT / "runs" / datetime.now().strftime("live-%Y%m%d-%H%M%S-%f")).resolve()
        output.mkdir(parents=True, exist_ok=False)
        print(f"采集 {size[0]}×{size[1]}，去畸变后送入 {target[0]}×{target[1]}", flush=True)
        print(f"结果目录 {output}", flush=True)
        process = subprocess.Popen([
            "docker", "run", "--rm", "--name", name,
            "-p", f"127.0.0.1:{args.port}:8765",
            "--mount", f"type=bind,source={output},target=/results",
            "cv-final-lsd-slam:indigo", "--live-map" if args.live_map else "--live",
        ])
        live_map = None
        with open_bridge(process, args.port) as connection:
            connection.sendall(CALIBRATION.pack(*target, *new_K.ravel()))
            if args.live_map:
                live_map = LiveMap(connection)
            try:
                stream_frames(connection, capture, frame, size, maps, args, live_map)
            except KeyboardInterrupt:
                pass
            finally:
                connection.shutdown(socket.SHUT_WR)
                if live_map is not None:
                    live_map.finish()
        capture.release()
        if not args.headless:
            cv.destroyAllWindows()
        if process.wait(timeout=65) != 0:
            raise RuntimeError(f"LSD-SLAM 未能导出完整结果，请查看 {output} 中的日志")
        if live_map is not None and live_map.count == 0:
            raise RuntimeError(f"本次未收到实时点云预览帧，请查看 {output / 'camera.log'}")
    finally:
        capture.release()
        if not args.headless:
            cv.destroyAllWindows()
        if process is not None and process.poll() is None:
            subprocess.run(["docker", "stop", "-t", "5", name], capture_output=True, timeout=20)
            process.wait(timeout=10)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--camera", type=int, default=1, help="Windows 摄像头编号")
    parser.add_argument("--calib", type=Path, default=ROOT.parent / "camera.npz")
    parser.add_argument("--backend", choices=("auto", "dshow", "msmf"), default="auto")
    parser.add_argument("--port", type=int, default=8765, help="本机桥接端口")
    parser.add_argument("--video", type=Path, help="用与标定匹配的视频验证实时输入链路")
    parser.add_argument("--live-map", action="store_true", help="采集时同时查看官方 LSD-SLAM 点云")
    parser.add_argument("--headless", action="store_true", help="关闭预览窗口")
    parser.add_argument("--seconds", type=float, help="自动结束采集的时间，单位为秒")
    parser.add_argument("--out", type=Path, help="结果目录，必须尚未创建")
    args = parser.parse_args()
    try:
        run(args)
    except (ValueError, RuntimeError, OSError, cv.error, subprocess.TimeoutExpired) as error:
        parser.exit(1, f"{error}\n")


if __name__ == "__main__":
    main()
