"""用同一台相机拍摄的棋盘格图像估计针孔相机内参和畸变参数。"""

import argparse
from pathlib import Path

import cv2 as cv
import numpy as np

from monocular_pose import read_image


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--images", type=Path, required=True, help="棋盘格照片所在目录")
    parser.add_argument("--cols", type=int, required=True, help="棋盘格横向内角点数")
    parser.add_argument("--rows", type=int, required=True, help="棋盘格纵向内角点数")
    parser.add_argument("--out", type=Path, default=Path("camera.npz"), help="标定参数输出文件")
    args = parser.parse_args()
    if min(args.cols, args.rows) < 3:
        parser.error("棋盘格两个方向的内角点数都至少为 3")
    if args.out.suffix.lower() != ".npz":
        parser.error("--out 要使用 .npz 扩展名")

    pattern = (args.cols, args.rows)
    board = np.zeros((args.cols * args.rows, 3), dtype=np.float32)
    # 这里只估计内参，棋盘格以一个格宽为坐标单位。
    board[:, :2] = np.mgrid[0:args.cols, 0:args.rows].T.reshape(-1, 2)
    object_points, image_points = [], []
    image_size = None
    extensions = {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff"}

    try:
        for path in sorted(args.images.iterdir()):
            if not path.is_file() or path.suffix.lower() not in extensions:
                continue
            gray = read_image(path, cv.IMREAD_GRAYSCALE)
            size = gray.shape[::-1]
            if image_size is not None and image_size != size:
                raise ValueError(f"{path.name} 的分辨率与其他标定图像不一致")
            image_size = size
            found, corners = cv.findChessboardCornersSB(gray, pattern)
            if found:
                object_points.append(board)
                image_points.append(corners)
            else:
                print(f"未找到完整棋盘格，跳过 {path.name}")

        if len(image_points) < 10:
            raise ValueError(f"只检测到 {len(image_points)} 张有效棋盘格图像，至少需要 10 张")
        rms, K, dist, _, _ = cv.calibrateCamera(object_points, image_points, image_size, None, None)
        args.out.parent.mkdir(parents=True, exist_ok=True)
        with args.out.open("wb") as handle:
            np.savez(handle, K=K, dist=dist, image_size=np.asarray(image_size))
        print(f"使用 {len(image_points)} 张图像，标定重投影误差 RMS {rms:.3f} px")
        print(f"相机参数已保存到 {args.out.resolve()}")
    except (OSError, ValueError, cv.error) as error:
        parser.exit(1, f"标定失败。{error}\n")


if __name__ == "__main__":
    main()
