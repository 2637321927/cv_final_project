"""读取 camera.npz，实时并排预览原始画面和去畸变画面。"""

import argparse
from pathlib import Path

import cv2 as cv
import numpy as np


def load_calibration(path):
    with np.load(path, allow_pickle=False) as data:
        K = np.asarray(data["K"], dtype=np.float64)
        dist = np.asarray(data["dist"], dtype=np.float64).reshape(-1)
        size = data["image_size"]

    if K.shape != (3, 3) or not np.isfinite(K).all() or min(K[0, 0], K[1, 1]) <= 0:
        raise ValueError("标定文件需要有效的 3×3 内参矩阵 K")
    if dist.size not in (4, 5, 8, 12, 14) or not np.isfinite(dist).all():
        raise ValueError("标定文件的畸变参数 dist 无效")
    if size.shape != (2,) or not np.issubdtype(size.dtype, np.integer) or np.any(size <= 0):
        raise ValueError("标定文件的 image_size 应是正整数形式的宽、高")
    return K, dist, (int(size[0]), int(size[1]))


def preview(camera_index, K, dist, size):
    width, height = size
    capture = cv.VideoCapture(camera_index)
    window = "Camera comparison | Q or Esc to quit"
    window_created = False
    label_height = 36

    try:
        if not capture.isOpened():
            raise ValueError(f"无法打开摄像头 {camera_index}，请检查连接、设备编号和相机权限")
        capture.set(cv.CAP_PROP_FRAME_WIDTH, width)
        capture.set(cv.CAP_PROP_FRAME_HEIGHT, height)

        # 两侧使用相同的内参和图像尺寸，映射表只需计算一次。
        map1, map2 = cv.initUndistortRectifyMap(K, dist, None, K, size, cv.CV_16SC2)

        while True:
            ok, frame = capture.read()
            if not ok or frame is None:
                raise ValueError("摄像头未返回画面，请检查设备是否被其他程序占用")
            actual_height, actual_width = frame.shape[:2]
            if (actual_width, actual_height) != size:
                raise ValueError(
                    f"摄像头实际输出 {actual_width}×{actual_height}，标定尺寸为 {width}×{height}。"
                    "请用支持的同一采集分辨率拍摄标定图像和预览画面"
                )

            corrected = cv.remap(frame, map1, map2, cv.INTER_LINEAR)
            if not window_created:
                comparison = np.empty((height + label_height, width * 2, *frame.shape[2:]), dtype=frame.dtype)
                comparison[:label_height] = 28
                for x, label in ((12, "Original"), (width + 12, "Undistorted")):
                    cv.putText(comparison, label, (x, 24), cv.FONT_HERSHEY_SIMPLEX,
                               0.6, (245, 245, 245), 1, cv.LINE_AA)

                cv.namedWindow(window, cv.WINDOW_NORMAL)
                window_created = True
                display_height, display_width = comparison.shape[:2]
                scale = min(1.0, 1280 / display_width, 720 / display_height)
                cv.resizeWindow(window, round(display_width * scale), round(display_height * scale))

            comparison[label_height:, :width] = frame
            comparison[label_height:, width:] = corrected
            cv.imshow(window, comparison)

            key = cv.waitKey(1) & 0xFF
            if key in (ord("q"), ord("Q"), 27):
                break
            try:
                if cv.getWindowProperty(window, cv.WND_PROP_VISIBLE) < 1:
                    break
            except cv.error:
                # 部分窗口后端在用户关闭窗口后会报告窗口不存在。
                break
    finally:
        capture.release()
        if window_created:
            cv.destroyAllWindows()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--calib", type=Path, default=Path("camera.npz"), help="相机标定文件")
    parser.add_argument("--camera", type=int, default=0, help="摄像头编号，默认 0")
    args = parser.parse_args()
    if args.camera < 0:
        parser.error("摄像头编号应从 0 开始")
    try:
        K, dist, size = load_calibration(args.calib)
        preview(args.camera, K, dist, size)
    except (OSError, KeyError, ValueError, cv.error) as error:
        parser.exit(1, f"预览失败。{error}\n")


if __name__ == "__main__":
    main()
