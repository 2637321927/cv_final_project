"""几何回环验证和同时优化所有关键帧、地图点的全局 BA。"""

from dataclasses import dataclass

import cv2 as cv
import numpy as np
from scipy.optimize import least_squares
from scipy.sparse import coo_matrix

from slam_tracking import Pose, matched_indices, project, solve_pose


@dataclass(frozen=True)
class LoopConstraint:
    current: int
    candidate: int
    pose: Pose
    point_ids: np.ndarray
    pixels: np.ndarray


@dataclass(frozen=True)
class BundleResult:
    poses: list[Pose]
    points: np.ndarray
    constraint: LoopConstraint
    report: dict


def detect_loop(keyframes, points, K, minimum_gap=8):
    current = len(keyframes) - 1
    if current < minimum_gap:
        return None
    end = current - minimum_gap
    candidates = np.linspace(0, end, min(24, end + 1), dtype=int)
    query = keyframes[current].features
    ranked = []
    for candidate in candidates:
        frame = keyframes[candidate]
        known = frame.point_ids >= 0
        ids = frame.point_ids[known]
        ia, ib = matched_indices(frame.features.descriptors[known], query.descriptors, 0.75)
        if len(ia) >= 25:
            ranked.append((len(ia), int(candidate), ids[ia], ib))
    ranked.sort(key=lambda item: item[0], reverse=True)
    centers = np.array([keyframe.pose.center for keyframe in keyframes])
    distance = np.r_[0.0, np.cumsum(np.linalg.norm(np.diff(centers, axis=0), axis=1))]

    for _, candidate, ids, indices in ranked[:5]:
        pose, keep = solve_pose(points[ids], query.pixels[indices], K, minimum=25, tolerance=2.8)
        if pose is None or len(keep) < 0.45 * len(ids):
            continue
        pixels = query.pixels[indices[keep]]
        # 分布过于集中的匹配（例如重复的单个标志）不能约束整帧位姿。
        if np.ptp(pixels, axis=0).min() < 0.12 * min(2 * K[0, 2], 2 * K[1, 2]):
            continue
        # 回到旧位置时，空间间隔应显著小于沿途走过的距离。
        gap = np.linalg.norm(pose.center - centers[candidate])
        if gap <= 0.60 * (distance[current] - distance[candidate]):
            return LoopConstraint(current, candidate, pose, ids[keep], pixels)
    return None


class BundleProblem:
    def __init__(self, poses, point_count, cameras, point_ids, pixels, K):
        self.first_pose = poses[0]
        self.pose_count = len(poses)
        self.point_count = point_count
        self.camera_dim = 6 * (len(poses) - 1)
        self.K = K
        self.camera_ids, self.point_ids, self.pixels = cameras, point_ids, pixels
        self.groups = [np.flatnonzero(cameras == index) for index in range(len(poses))]
        self.baseline = np.linalg.norm(poses[1].center - poses[0].center)
        self.baseline_weight = K[0, 0] / max(self.baseline, 1e-6)

        rows = np.arange(2 * len(pixels)).reshape(-1, 2)
        point_cols = self.camera_dim + point_ids[:, None] * 3 + np.arange(3)
        self.moving = cameras != 0
        cam_cols = (cameras[self.moving, None] - 1) * 6 + np.arange(6)
        self.rows = np.concatenate((np.repeat(rows.ravel(), 3), np.repeat(rows[self.moving].ravel(), 6),
                                    np.full(3, 2 * len(pixels))))
        self.cols = np.concatenate((np.repeat(point_cols, 2, axis=0).ravel(),
                                    np.repeat(cam_cols, 2, axis=0).ravel(), np.arange(3, 6)))

    def pack(self, poses, points):
        params = [np.r_[cv.Rodrigues(pose.R)[0].ravel(), pose.t] for pose in poses[1:]]
        return np.concatenate((np.concatenate(params), points.ravel()))

    def unpack(self, values):
        blocks = values[:self.camera_dim].reshape(-1, 6)
        poses = [self.first_pose, *(Pose(cv.Rodrigues(block[:3])[0], block[3:]) for block in blocks)]
        return poses, values[self.camera_dim:].reshape(self.point_count, 3)

    def residuals(self, values):
        poses, points = self.unpack(values)
        residual = np.empty_like(self.pixels)
        for pose, group in zip(poses, self.groups):
            camera = pose.camera_points(points[self.point_ids[group]])
            residual[group] = project(camera, self.K) - self.pixels[group]
        length = np.linalg.norm(poses[1].center - poses[0].center)
        return np.r_[residual.ravel(), self.baseline_weight * (length - self.baseline)]

    def jacobian(self, values):
        poses, points = self.unpack(values)
        point_jac = np.empty((len(self.pixels), 2, 3))
        camera_jac = np.empty((len(self.pixels), 2, 6))
        for index, (pose, group) in enumerate(zip(poses, self.groups)):
            if not len(group):
                continue
            world = points[self.point_ids[group]]
            camera = pose.camera_points(world)
            z = np.maximum(camera[:, 2], 1e-8)
            derivative = np.broadcast_to(self.K[:2], (len(group), 2, 3)).copy()
            derivative[:, :, 2] -= project(camera, self.K)
            derivative /= z[:, None, None]
            point_jac[group] = derivative @ pose.R
            if index:
                k = 6 * (index - 1)
                _, jac = cv.projectPoints(world, values[k:k + 3], pose.t, self.K, None)
                camera_jac[group] = jac[:, :6].reshape(-1, 2, 6)

        # 初始化使用首帧为世界原点，因此长度约束只对第二帧平移求导。
        t = poses[1].t
        baseline_jac = self.baseline_weight * t / max(np.linalg.norm(t), 1e-8)
        entries = np.r_[point_jac.ravel(), camera_jac[self.moving].ravel(), baseline_jac]
        return coo_matrix((entries, (self.rows, self.cols)), shape=(2 * len(self.pixels) + 1, len(values))).tocsr()


def global_bundle_adjustment(poses, points, observations, older_loops, closure, K, iterations=22):
    cameras, indices, pixels = [], [], []
    closures = (*older_loops, closure)
    loop_points_by_camera = {constraint.current: constraint.point_ids for constraint in closures}
    for index, (point_ids, xy) in enumerate(observations):
        if index in loop_points_by_camera:
            # 已被局部跟踪关联的回环观测只加入一次。
            regular = ~np.isin(point_ids, loop_points_by_camera[index])
            point_ids, xy = point_ids[regular], xy[regular]
        cameras.append(np.full(len(point_ids), index, dtype=int))
        indices.append(point_ids)
        pixels.append(xy)
    normal_count = sum(map(len, indices))
    for constraint in closures:
        cameras.append(np.full(len(constraint.point_ids), constraint.current, dtype=int))
        indices.append(constraint.point_ids)
        pixels.append(constraint.pixels)
    cameras, indices, pixels = np.concatenate(cameras), np.concatenate(indices), np.concatenate(pixels)
    problem = BundleProblem(poses, len(points), cameras, indices, pixels, K)
    start = problem.pack(poses, points)
    before = np.linalg.norm(problem.residuals(start)[:-1].reshape(-1, 2), axis=1)

    # 回环的 PnP 提供初值。只在回环区间内逐步施加一部分修正，随后由 BA 联合估计。
    correction = closure.pose.center - poses[closure.current].center
    delta_R = closure.pose.R @ poses[closure.current].R.T
    rotation_vector = cv.Rodrigues(delta_R)[0].ravel()
    seeded = poses.copy()
    for index in range(max(2, closure.candidate + 1), closure.current + 1):
        fraction = 0.45 * (index - closure.candidate) / (closure.current - closure.candidate)
        rotation = cv.Rodrigues(fraction * rotation_vector)[0] @ poses[index].R
        center = poses[index].center + fraction * correction
        seeded[index] = Pose(rotation, -rotation @ center)
    guess = problem.pack(seeded, points)
    if np.median(np.abs(problem.residuals(guess))) > 4 * max(1, np.median(np.abs(problem.residuals(start)))):
        guess = start

    result = least_squares(problem.residuals, guess, jac=problem.jacobian, method="trf",
                           tr_solver="lsmr", x_scale="jac", loss="soft_l1", f_scale=2.0,
                           max_nfev=iterations, ftol=1e-3)
    after = np.linalg.norm(result.fun[:-1].reshape(-1, 2), axis=1)
    last = slice(-len(closure.point_ids), None)
    loop_before, loop_after = float(np.median(before[last])), float(np.median(after[last]))
    normal_before, normal_after = float(np.median(before[:normal_count])), float(np.median(after[:normal_count]))
    if (not np.isfinite(result.x).all() or loop_after > 3.5 or loop_after > loop_before + 0.10
            or normal_after > max(2.0, normal_before + 1.0)):
        return None
    final_poses, final_points = problem.unpack(result.x)
    positive = sum(np.count_nonzero(pose.camera_points(final_points[indices[group]])[:, 2] > 0)
                   for pose, group in zip(final_poses, problem.groups))
    if positive < 0.99 * len(indices):
        return None
    report = {
        "current_keyframe": closure.current, "candidate_keyframe": closure.candidate,
        "optimized_keyframes": len(poses), "optimized_points": len(points),
        "verified_loop_observations": len(closure.point_ids),
        "loop_median_px_before": loop_before, "loop_median_px_after": loop_after,
        "local_median_px_before": normal_before, "local_median_px_after": normal_after,
        "endpoint_gap_before": float(np.linalg.norm(poses[closure.current].center - poses[closure.candidate].center)),
        "endpoint_gap_after": float(np.linalg.norm(final_poses[closure.current].center - final_poses[closure.candidate].center)),
        "solver_evaluations": int(result.nfev),
    }
    return BundleResult(final_poses, final_points, closure, report)


def close_loop(tracker, prior, iterations):
    closure = detect_loop(tracker.keyframes, tracker.points, tracker.K)
    if closure is None:
        return None
    observations = [tracker.observations(index) for index in range(len(tracker.keyframes))]
    return global_bundle_adjustment(tracker.poses(), tracker.points, observations, prior, closure, tracker.K, iterations)
