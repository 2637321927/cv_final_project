"""从单个真实摄像头实时估计位姿、构建半稠密点云。"""

import argparse
from concurrent.futures import ThreadPoolExecutor
import csv
from dataclasses import asdict, dataclass
from datetime import datetime
import json
from pathlib import Path
import time

import cv2 as cv
import numpy as np

from preview_undistorted_camera import load_calibration
from semi_dense_map import DepthView, PointCloud, estimate_depth
from slam_optimization import close_loop
from slam_tracking import Tracker
from slam_viewer import Viewer


@dataclass(frozen=True)
class Profile:
    image_width: int
    features: int
    local_points: int
    keyframe_gap: int
    depth_points: int
    depth_steps: int
    cloud_points: int
    ba_evaluations: int
    opencv_threads: int


PROFILES = {
    "desktop": Profile(960, 1800, 2400, 5, 4200, 48, 130_000, 22, 3),
    "embedded": Profile(640, 1050, 1500, 7, 1800, 32, 50_000, 14, 2),
}
BACKENDS = {"auto": cv.CAP_ANY, "dshow": cv.CAP_DSHOW, "msmf": cv.CAP_MSMF, "v4l2": cv.CAP_V4L2}
WORKER_ERRORS = (cv.error, ValueError, RuntimeError, np.linalg.LinAlgError)


def rectification(K, dist, size, max_width):
    width, height = size
    proc_width = min(width, max_width)
    proc_height = max(1, round(height * proc_width / width))
    proc_K = np.diag([proc_width / width, proc_height / height, 1]) @ K
    maps = cv.initUndistortRectifyMap(K, dist, None, proc_K, (proc_width, proc_height), cv.CV_16SC2)
    mask = cv.remap(np.full((height, width), 255, dtype=np.uint8), *maps, cv.INTER_NEAREST)
    mask = cv.erode(mask, np.ones((9, 9), dtype=np.uint8), borderType=cv.BORDER_CONSTANT, borderValue=0)
    return proc_K, maps, mask


class LiveSLAM:
    def __init__(self, K, mask, profile, enable_loop):
        self.K = K
        self.mask = mask
        self.profile = profile
        self.tracker = Tracker(K, mask, profile.features, profile.local_points, profile.keyframe_gap)
        self.cloud = PointCloud(K, profile.cloud_points)
        self.enable_loop = enable_loop
        self.depth_pool = ThreadPoolExecutor(max_workers=1, thread_name_prefix="depth")
        self.loop_pool = ThreadPoolExecutor(max_workers=1, thread_name_prefix="loop")
        self.depth_future = None
        self.loop_future = None
        self.pending_depth = None
        self.depth_tasks = 0
        self.depth_updates = 0
        self.last_closure = -100
        self.accepted_constraints = []
        self.loop_reports = []
        self.worker_errors = []

    def submit_depth(self, index):
        current = self.tracker.keyframes[index]
        reference_id = current.source_id
        if reference_id is None:
            return
        frames = self.tracker.keyframes
        reference = frames[reference_id]
        earlier_id = reference.source_id
        if earlier_id is None:
            return
        ids, _ = self.tracker.observations(reference_id)
        depths = reference.pose.camera_points(self.tracker.points[ids])[:, 2]
        depths = depths[np.isfinite(depths) & (depths > 0)]
        if len(depths) < 15:
            return
        near, far = np.percentile(depths, [7, 93])
        earlier = frames[earlier_id]
        baseline = min(np.linalg.norm(view.pose.center - reference.pose.center) for view in (earlier, current))
        if baseline / np.median(depths) < 0.015:
            return
        depth_range = max(0.08, 0.65 * near), max(1.30 * far, 0.15)
        self.depth_tasks += 1
        self.depth_future = self.depth_pool.submit(
            estimate_depth, DepthView(reference_id, reference.pose, reference.jpeg),
            (DepthView(earlier_id, earlier.pose, earlier.jpeg), DepthView(index, current.pose, current.jpeg)),
            self.K, self.mask, depth_range, self.profile.depth_points, self.profile.depth_steps,
        )

    def collect_workers(self):
        if self.loop_future is not None and self.loop_future.done():
            try:
                optimized = self.loop_future.result()
                if optimized is not None:
                    for keyframe, pose in zip(self.tracker.keyframes, optimized.poses):
                        keyframe.pose = pose
                    self.tracker.points = optimized.points
                    self.cloud.update_poses(optimized.poses)
                    self.accepted_constraints.append(optimized.constraint)
                    self.loop_reports.append(optimized.report)
                    self.last_closure = optimized.constraint.current
                    print(f"回环和全局 BA 已完成，关键帧 {self.last_closure}，"
                          f"回环中位误差 {optimized.report['loop_median_px_after']:.2f} px")
            except WORKER_ERRORS as error:
                self.worker_errors.append(f"回环/BA：{error}")
            finally:
                self.loop_future = None

        if self.depth_future is not None and self.depth_future.done():
            try:
                count = self.cloud.add(self.depth_future.result(), self.tracker.poses())
                self.depth_updates += int(count > 0)
            except WORKER_ERRORS as error:
                self.worker_errors.append(f"半稠密建图：{error}")
            finally:
                self.depth_future = None

    def process(self, image, number, timestamp):
        self.collect_workers()
        # 全局优化期间继续定位。关键帧图短暂停止增长，使后台求解面对一致的快照。
        result = self.tracker.process(image, number, timestamp, allow_mapping=self.loop_future is None)
        keyframe = result.new_keyframe
        if keyframe is not None and keyframe >= 2:
            self.pending_depth = keyframe
            if self.enable_loop and keyframe >= 8 and keyframe - self.last_closure >= 8:
                self.loop_future = self.loop_pool.submit(close_loop, self.tracker, tuple(self.accepted_constraints),
                                                         self.profile.ba_evaluations)
        if self.depth_future is None and self.pending_depth is not None:
            self.submit_depth(self.pending_depth)
            self.pending_depth = None
        return result

    def close(self):
        self.loop_pool.shutdown(wait=True)
        self.depth_pool.shutdown(wait=True)
        self.collect_workers()


def write_run(folder, slam, records, args, raw_size, end_time):
    columns = ["frame", "time_s", "state", "inliers", "sparse_points", "keyframes", "processing_ms"]
    with (folder / "frames.csv").open("w", encoding="utf-8", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(columns)
        writer.writerows(records)

    tracker = slam.tracker
    poses = [{"frame": frame, "time_s": timestamp,
              "T_world_from_camera": relative.compose(tracker.keyframes[anchor].pose).camera_to_world().tolist()}
             for frame, timestamp, anchor, relative in tracker.trajectory]
    (folder / "trajectory.json").write_text(json.dumps(poses, indent=2), encoding="utf-8")
    (folder / "loop_closures.json").write_text(json.dumps(slam.loop_reports, indent=2), encoding="utf-8")

    points, colors = slam.cloud.points()
    with (folder / "semi_dense_map.ply").open("w", encoding="ascii", newline="\n") as handle:
        handle.write(f"ply\nformat ascii 1.0\nelement vertex {len(points)}\n"
                     "property float x\nproperty float y\nproperty float z\n"
                     "property uchar red\nproperty uchar green\nproperty uchar blue\nend_header\n")
        np.savetxt(handle, np.column_stack((points, colors[:, ::-1])), fmt=("%.8g", "%.8g", "%.8g", "%d", "%d", "%d"))

    lost = sum(record[2].startswith("Tracking lost") for record in records)
    tracking = sum(record[2] == "Tracking" for record in records)
    timing = [record[-1] for record in records]
    summary = {
        "profile": args.profile, "settings": asdict(slam.profile), "input_resolution": raw_size,
        "camera_index": args.camera, "backend": args.backend, "loop_enabled": not args.no_loop,
        "capture_duration_s": round(end_time, 3), "processed_frames": len(records),
        "average_processing_fps": len(records) / max(end_time, 1e-9),
        "processing_ms_median": float(np.median(timing)) if timing else None,
        "processing_ms_p95": float(np.percentile(timing, 95)) if timing else None,
        "tracking_frames": tracking, "tracking_lost_frames": lost,
        "tracking_rate_after_initialization": tracking / (tracking + lost) if tracking + lost else None,
        "keyframes": len(tracker.keyframes), "sparse_landmarks": len(tracker.points),
        "depth_jobs": slam.depth_tasks, "successful_depth_updates": slam.depth_updates,
        "semi_dense_points": len(points), "accepted_loops": len(slam.loop_reports),
        "worker_errors": slam.worker_errors,
    }
    (folder / "summary.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"结果已保存到 {folder.resolve()}")


def run(args):
    profile = PROFILES[args.profile]
    K, dist, raw_size = load_calibration(args.calib)
    cv.setNumThreads(profile.opencv_threads)
    proc_K, maps, mask = rectification(K, dist, raw_size, profile.image_width)
    camera = cv.VideoCapture(args.camera, BACKENDS[args.backend])
    slam = viewer = None
    records = []
    start = None
    try:
        if not camera.isOpened():
            raise RuntimeError(f"无法打开摄像头 {args.camera}，请检查设备编号、后端和系统相机权限")
        camera.set(cv.CAP_PROP_FRAME_WIDTH, raw_size[0])
        camera.set(cv.CAP_PROP_FRAME_HEIGHT, raw_size[1])
        slam = LiveSLAM(proc_K, mask, profile, not args.no_loop)
        if not args.headless:
            viewer = Viewer()
        folder = args.out or Path("runs") / datetime.now().strftime("%Y%m%d-%H%M%S-%f")
        folder.mkdir(parents=True, exist_ok=False)
        start = time.perf_counter()
        end_time = 0.0
        failed_reads = 0
        fps = 0.0
        previous = start
        print("摄像头已打开，请对准有纹理的静态场景并缓慢横移完成初始化")

        while not args.max_seconds or end_time < args.max_seconds:
            ok, frame = camera.read()
            now = time.perf_counter()
            end_time = now - start
            if not ok or frame is None:
                failed_reads += 1
                if failed_reads >= 10:
                    raise RuntimeError("摄像头连续读帧失败")
                time.sleep(0.02)
                continue
            failed_reads = 0
            actual_size = frame.shape[1], frame.shape[0]
            if actual_size != raw_size:
                raise ValueError(f"设备输出 {actual_size[0]}×{actual_size[1]}，标定文件要求 {raw_size[0]}×{raw_size[1]}。"
                                 "请检查设备编号和后端，或在实际采集模式下重新标定")
            if frame.ndim == 2:
                frame = cv.cvtColor(frame, cv.COLOR_GRAY2BGR)
            image = cv.remap(frame, *maps, cv.INTER_LINEAR)
            result = slam.process(image, len(records), end_time)
            instantaneous = 1 / max(now - previous, 1e-6)
            fps = 0.90 * fps + 0.10 * instantaneous if records else instantaneous
            previous = now
            if viewer is not None:
                viewer.draw(image, result, slam.tracker, slam.cloud, fps, now, slam.loop_future is not None)
            elapsed_ms = (time.perf_counter() - now) * 1000
            records.append((len(records), round(end_time, 6), result.state, result.inliers,
                            len(slam.tracker.points), len(slam.tracker.keyframes), round(elapsed_ms, 3)))
            if viewer is not None and not viewer.keep_open():
                break
    except KeyboardInterrupt:
        pass
    finally:
        duration = time.perf_counter() - start if start is not None else 0.0
        camera.release()
        if viewer is not None:
            viewer.close()
        if slam is not None:
            slam.close()
        if start is not None:
            write_run(folder, slam, records, args, raw_size, duration)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--calib", type=Path, default=Path("camera.npz"), help="相机标定文件")
    parser.add_argument("--camera", type=int, default=0, help="摄像头编号")
    parser.add_argument("--backend", choices=BACKENDS, default="auto", help="OpenCV 摄像头后端")
    parser.add_argument("--profile", choices=PROFILES, default="desktop", help="计算量配置")
    parser.add_argument("--no-loop", action="store_true", help="关闭回环和全局 BA，用于对照实验")
    parser.add_argument("--headless", action="store_true", help="关闭窗口，在终端采集性能数据")
    parser.add_argument("--max-seconds", type=float, default=0.0, help="运行时限，默认持续运行")
    parser.add_argument("--out", type=Path, help="输出目录，默认在 runs 中创建新目录")
    args = parser.parse_args()
    if args.camera < 0 or not np.isfinite(args.max_seconds) or args.max_seconds < 0:
        parser.error("摄像头编号和运行时限必须为非负数")
    try:
        run(args)
    except (OSError, KeyError, ValueError, RuntimeError, cv.error) as error:
        parser.exit(1, f"运行失败。{error}\n")


if __name__ == "__main__":
    main()
