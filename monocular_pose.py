"""从前两帧建立稀疏地图，用该地图估计第三帧的位姿。"""

import argparse
import json
from pathlib import Path

import cv2 as cv
import numpy as np


def read_image(path, mode=cv.IMREAD_COLOR):
    image = cv.imdecode(np.frombuffer(path.read_bytes(), np.uint8), mode)
    if image is None:
        raise ValueError(f"无法读取图像 {path}")
    return image


def read_video_frames(path, indices):
    if not 0 <= indices[0] < indices[1] < indices[2]:
        raise ValueError("三个帧号必须非负并严格递增")
    capture = cv.VideoCapture(str(path))
    frames = []
    try:
        if not capture.isOpened():
            raise ValueError(f"无法打开视频 {path}")
        for index in range(indices[-1] + 1):
            ok, frame = capture.read()
            if not ok:
                raise ValueError(f"视频在读到目标帧之前结束或解码失败，当前帧号 {index}")
            if index in indices:
                frames.append(frame)
    finally:
        capture.release()
    return frames


def ratio_matches(query, train, ratio=0.78):
    """通过距离比率和双向最近邻筛除容易混淆的匹配。"""
    if query is None or train is None or len(query) == 0 or len(train) < 2:
        return []
    matcher = cv.BFMatcher(cv.NORM_HAMMING)
    backward = {match.queryIdx: match.trainIdx for match in matcher.match(train, query)}
    matches = []
    for pair in matcher.knnMatch(query, train, k=2):
        if len(pair) != 2:
            continue
        best, other = pair
        if best.distance < ratio * other.distance and backward[best.trainIdx] == best.queryIdx:
            matches.append(best)
    return matches


def undistorted_pixels(keypoints, indices, K, dist):
    pixels = np.array([keypoints[index].pt for index in indices], dtype=np.float64)
    return cv.undistortPoints(pixels.reshape(-1, 1, 2), K, dist, P=K).reshape(-1, 2)


def initialize_map(features1, features2, K, dist):
    """返回第二帧相对第一帧的位姿，以及和第二帧描述子对应的地图点。"""
    keypoints1, descriptors1 = features1
    keypoints2, descriptors2 = features2
    matches = ratio_matches(descriptors1, descriptors2)
    if len(matches) < 15:
        raise ValueError(f"初始化匹配只有 {len(matches)} 对。请选纹理丰富、有重叠的两帧")

    indices1 = np.array([match.queryIdx for match in matches])
    indices2 = np.array([match.trainIdx for match in matches])
    pixels1 = undistorted_pixels(keypoints1, indices1, K, dist)
    pixels2 = undistorted_pixels(keypoints2, indices2, K, dist)
    essential, mask = cv.findEssentialMat(
        pixels1, pixels2, K, method=cv.RANSAC, prob=0.999, threshold=1.5
    )
    if essential is None or essential.shape != (3, 3) or mask is None:
        raise ValueError("本质矩阵估计失败。请尝试有明显横向平移的帧对")

    _, rotation, translation, mask = cv.recoverPose(essential, pixels1, pixels2, K, mask=mask)
    inliers = mask.ravel() != 0
    if np.count_nonzero(inliers) < 15:
        raise ValueError("通过位姿检查的匹配太少。请选有视差且重叠充分的两帧")

    pixels1, pixels2 = pixels1[inliers], pixels2[inliers]
    indices1, indices2 = indices1[inliers], indices2[inliers]
    projection1 = K @ np.eye(3, 4)
    projection2 = K @ np.hstack((rotation, translation))
    homogeneous = cv.triangulatePoints(projection1, projection2, pixels1.T, pixels2.T).T
    finite = np.isfinite(homogeneous).all(axis=1) & (np.abs(homogeneous[:, 3]) > 1e-10)
    homogeneous = homogeneous[finite]
    points = homogeneous[:, :3] / homogeneous[:, 3:]
    pixels1, pixels2 = pixels1[finite], pixels2[finite]
    indices1, indices2 = indices1[finite], indices2[finite]
    points2 = points @ rotation.T + translation.ravel()

    # 先检查两个相机坐标系中的深度，然后计算视差与重投影误差。
    visible = (points[:, 2] > 1e-8) & (points2[:, 2] > 1e-8)
    points, points2 = points[visible], points2[visible]
    pixels1, pixels2 = pixels1[visible], pixels2[visible]
    indices1, indices2 = indices1[visible], indices2[visible]
    reproj1 = np.linalg.norm(project_pixels(points, K) - pixels1, axis=1)
    reproj2 = np.linalg.norm(project_pixels(points2, K) - pixels2, axis=1)

    center2 = -(rotation.T @ translation).ravel()
    rays2 = points - center2
    cos_angle = np.sum(points * rays2, axis=1) / (
        np.linalg.norm(points, axis=1) * np.linalg.norm(rays2, axis=1)
    )
    parallax = np.degrees(np.arccos(np.clip(cos_angle, -1.0, 1.0)))
    good = (parallax >= 1.0) & (reproj1 <= 2.5) & (reproj2 <= 2.5)
    if np.count_nonzero(good) < 15:
        raise ValueError("可靠的三角化点太少。请增加横移距离并保持相同物体可见")

    return rotation, translation, points[good], descriptors2[indices2[good]], indices1[good]


def project_pixels(camera_points, K):
    homogeneous = camera_points @ K.T
    return homogeneous[:, :2] / homogeneous[:, 2:]


def track_third_frame(features3, map_points, map_descriptors, K, dist):
    keypoints3, descriptors3 = features3
    matches = ratio_matches(map_descriptors, descriptors3)
    if len(matches) < 10:
        raise ValueError(f"第三帧只有 {len(matches)} 对 3D–2D 匹配。请选与前两帧重叠更大的画面")

    points = np.array([map_points[match.queryIdx] for match in matches], dtype=np.float64)
    pixels = np.array([keypoints3[match.trainIdx].pt for match in matches], dtype=np.float64)
    # 此处使用原图上的像素坐标，把相机畸变系数交给 PnP 和重投影。
    ok, rotation_vector, translation, inliers = cv.solvePnPRansac(
        points, pixels, K, dist, iterationsCount=300, reprojectionError=3.0,
        confidence=0.999, flags=cv.SOLVEPNP_EPNP,
    )
    if not ok or inliers is None or len(inliers) < 10:
        raise ValueError("第三帧的 PnP 内点不足。请选择运动模糊较少、重叠更多的图像")

    inliers = inliers.ravel()
    points, pixels = points[inliers], pixels[inliers]
    rotation_vector, translation = cv.solvePnPRefineLM(
        points, pixels, K, dist, rotation_vector, translation
    )
    rotation, _ = cv.Rodrigues(rotation_vector)
    projected, _ = cv.projectPoints(points, rotation_vector, translation, K, dist)
    projected = projected.reshape(-1, 2)
    errors = np.linalg.norm(pixels - projected, axis=1)
    depth = (points @ rotation.T + translation.ravel())[:, 2]
    good = (errors <= 3.0) & (depth > 0)
    if np.count_nonzero(good) < 10:
        raise ValueError("位姿优化后通过验证的第三帧内点不足")
    return rotation, translation, pixels[good], projected[good], errors[good]


def camera_to_world(rotation, translation):
    """OpenCV 的 PnP 位姿从地图到相机，输出时求逆便于画相机轨迹。"""
    pose = np.eye(4)
    pose[:3, :3] = rotation.T
    pose[:3, 3] = -(rotation.T @ translation).ravel()
    return pose.tolist()


def write_outputs(folder, labels, images, keypoints1, initial, tracked):
    rotation2, translation2, points, _, indices1 = initial
    rotation3, translation3, pixels, projected, errors = tracked
    folder.mkdir(parents=True, exist_ok=True)
    poses = [
        {"frame": label, "T_world_from_camera": pose}
        for label, pose in zip(labels, [
            np.eye(4).tolist(),
            camera_to_world(rotation2, translation2),
            camera_to_world(rotation3, translation3),
        ])
    ]
    report = {
        "poses": poses,
        "scale_note": "The initialization baseline equals one map unit.",
        "map_points": len(points),
        "pnp_inliers": len(errors),
        "median_reprojection_error_px": float(np.median(errors)),
        "rmse_reprojection_error_px": float(np.sqrt(np.mean(errors ** 2))),
    }
    (folder / "poses.json").write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")

    with (folder / "sparse_map.ply").open("w", encoding="ascii") as handle:
        handle.write(
            f"ply\nformat ascii 1.0\nelement vertex {len(points)}\n"
            "property float x\nproperty float y\nproperty float z\n"
            "property uchar red\nproperty uchar green\nproperty uchar blue\nend_header\n"
        )
        for (x, y, z), index in zip(points, indices1):
            u, v = np.floor(keypoints1[index].pt).astype(int)
            blue, green, red = images[0][v, u]
            handle.write(f"{x:.8g} {y:.8g} {z:.8g} {red} {green} {blue}\n")

    overlay = images[2].copy()
    for observed, predicted in zip(np.rint(pixels).astype(int), np.rint(projected).astype(int)):
        cv.circle(overlay, tuple(observed), 4, (30, 230, 70), 1, cv.LINE_AA)
        cv.drawMarker(overlay, tuple(predicted), (0, 155, 255), cv.MARKER_CROSS, 5, 1, cv.LINE_AA)
    ok, encoded = cv.imencode(".png", overlay)
    if not ok:
        raise ValueError("重投影图编码失败")
    (folder / "reprojection.png").write_bytes(encoded.tobytes())

    print(f"稀疏地图点 {len(points)}，第三帧内点 {len(errors)}")
    print(f"第三帧重投影误差中位数 {report['median_reprojection_error_px']:.2f} px")
    print(f"结果已保存到 {folder.resolve()}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--images", type=Path, nargs=3, metavar="PATH", help="按拍摄顺序给出三张图")
    source.add_argument("--video", type=Path, help="已录制的单目视频")
    parser.add_argument("--frames", type=int, nargs=3, metavar="INDEX", help="三个从 0 开始的视频帧号")
    parser.add_argument("--calib", type=Path, required=True, help="标定脚本生成的 .npz 文件")
    parser.add_argument("--out", type=Path, default=Path("result"), help="位姿、点云和重投影图的输出目录")
    args = parser.parse_args()
    if (args.video is None) != (args.frames is None):
        parser.error("--video 和 --frames 需要一起使用")

    try:
        with np.load(args.calib, allow_pickle=False) as calibration:
            K = np.asarray(calibration["K"], dtype=np.float64)
            dist = np.asarray(calibration["dist"], dtype=np.float64)
            width, height = calibration["image_size"]
        if K.shape != (3, 3) or not np.isfinite(K).all() or min(K[0, 0], K[1, 1]) <= 0:
            raise ValueError("标定文件需要有效的 3×3 相机内参矩阵 K")
        if dist.size not in (4, 5, 8, 12, 14) or not np.isfinite(dist).all():
            raise ValueError("标定文件的畸变参数 dist 无效")
        if args.video is not None:
            images = read_video_frames(args.video, args.frames)
            labels = args.frames
        else:
            images = [read_image(path) for path in args.images]
            labels = [path.name for path in args.images]
        if any(image.shape[:2] != (height, width) for image in images):
            raise ValueError(f"图像尺寸与标定尺寸 {width}×{height} 不一致")

        orb = cv.ORB_create(nfeatures=3500)
        features = [orb.detectAndCompute(cv.cvtColor(image, cv.COLOR_BGR2GRAY), None) for image in images]
        initial = initialize_map(features[0], features[1], K, dist)
        tracked = track_third_frame(features[2], initial[2], initial[3], K, dist)
        write_outputs(args.out, labels, images, features[0][0], initial, tracked)
    except (OSError, KeyError, ValueError, cv.error) as error:
        parser.exit(1, f"运行失败。{error}\n")


if __name__ == "__main__":
    main()
