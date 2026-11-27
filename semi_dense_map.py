"""沿极线估计半稠密深度，并在两个独立视角间验证。"""

from dataclasses import dataclass

import cv2 as cv
import numpy as np

from slam_tracking import Pose, triangulate


@dataclass(frozen=True)
class DepthView:
    index: int
    pose: Pose
    jpeg: np.ndarray


@dataclass(frozen=True)
class DepthObservations:
    reference: int
    targets: tuple[int, int]
    pixels: np.ndarray
    matches: tuple[np.ndarray, np.ndarray]
    colors: np.ndarray

    def points(self, poses, K):
        reference = poses[self.reference]
        first, good1 = triangulate(self.pixels, self.matches[0], reference, poses[self.targets[0]], K, 0.65)
        second, good2 = triangulate(self.pixels, self.matches[1], reference, poses[self.targets[1]], K, 0.65)
        z1 = reference.camera_points(first)[:, 2]
        z2 = reference.camera_points(second)[:, 2]
        consistent = np.abs(z1 - z2) <= 0.20 * np.maximum(z1, z2)
        good = good1 & good2 & consistent
        return (first[good] + second[good]) * 0.5, self.colors[good]


OFFSETS = ((-2, -2), (0, -2), (2, -2), (-2, 0), (0, 0), (2, 0), (-2, 2), (0, 2), (2, 2))


def select_pixels(gray, valid, limit):
    dx = cv.Sobel(gray, cv.CV_32F, 1, 0, ksize=3)
    dy = cv.Sobel(gray, cv.CV_32F, 0, 1, ksize=3)
    strength = cv.magnitude(dx, dy)
    height, width = gray.shape
    step = max(3, int(np.sqrt(width * height / max(1, limit))))
    rows, cols = (height // step) * step, (width // step) * step
    if rows == 0 or cols == 0:
        return np.empty((0, 2), np.int32)
    strength[valid == 0] = 0
    grid = strength[:rows, :cols].reshape(rows // step, step, cols // step, step)
    grid = grid.transpose(0, 2, 1, 3).reshape(rows // step, cols // step, step * step)
    strongest = grid.argmax(axis=2)
    sy, sx = np.indices(strongest.shape)
    y, x = sy * step + strongest // step, sx * step + strongest % step
    good = (strength[y, x] >= 55) & (x >= 2) & (y >= 2) & (x + 2 < width) & (y + 2 < height)
    y, x = y[good], x[good]
    order = np.argsort(-strength[y, x])[:limit]
    return np.column_stack((x[order], y[order])).astype(np.int32)


def find_depth_matches(gray, pixels, patches, rays, inverse_depths, K, relative, valid):
    transformed = rays @ relative.R.T
    projected = transformed[:, None, :] + inverse_depths[None, :, None] * relative.t
    positive = projected[:, :, 2] > 1e-6
    mapped = projected @ K.T
    coordinates = mapped[:, :, :2] / np.maximum(mapped[:, :, 2:], 1e-6)
    x = coordinates[:, :, 0].astype(np.float32)
    y = coordinates[:, :, 1].astype(np.float32)
    inside = cv.remap(valid, x, y, cv.INTER_NEAREST) > 0

    # 零均值归一化互相关减轻全局亮度、对比度变化的影响。
    sums = np.zeros_like(x)
    squares = np.zeros_like(x)
    cross = np.zeros_like(x)
    for offset, (dx, dy) in enumerate(OFFSETS):
        sample = cv.remap(gray, x + dx, y + dy, cv.INTER_LINEAR)
        sums += sample
        squares += sample * sample
        cross += sample * patches[:, offset, None]
    variance = np.maximum(squares - sums * sums / len(OFFSETS), 0)
    score = cross / np.sqrt(np.maximum(variance, 1e-6))
    score[~(inside & positive) | (variance < 130)] = -2
    index = score.argmax(axis=1)
    rows = np.arange(len(pixels))
    best = score[rows, index]
    different = np.abs(np.arange(len(inverse_depths))[None, :] - index[:, None]) > 2
    alternative = np.where(different, score, -2).max(axis=1)
    good = (best >= 0.74) & (best - alternative > 0.045)
    good &= (index > 0) & (index < len(inverse_depths) - 1)

    # 用最优逆深度两侧的采样做亚步长插值。
    clipped = np.clip(index, 1, len(inverse_depths) - 2)
    left, center, right = (score[rows, clipped + offset] for offset in (-1, 0, 1))
    curvature = left - 2 * center + right
    step = np.zeros(len(pixels))
    np.divide(0.5 * (left - right), curvature, out=step, where=curvature < -1e-6)
    rho = inverse_depths[index] + np.clip(step, -0.5, 0.5) * (inverse_depths[1] - inverse_depths[0])
    refined = (transformed + rho[:, None] * relative.t) @ K.T
    return refined[:, :2] / np.maximum(refined[:, 2:], 1e-6), rho, good


def estimate_depth(reference, targets, K, valid, depth_range, point_limit, steps):
    color = cv.imdecode(reference.jpeg, cv.IMREAD_COLOR)
    gray = cv.cvtColor(color, cv.COLOR_BGR2GRAY).astype(np.float32)
    pixels = select_pixels(gray, valid, point_limit)
    x, y = pixels.T
    patches = np.stack([gray[y + dy, x + dx] for dx, dy in OFFSETS], axis=1)
    patches -= patches.mean(axis=1, keepdims=True)
    norms = np.linalg.norm(patches, axis=1)
    textured = norms >= 22
    pixels = pixels[textured]
    if not len(pixels):
        return None
    patches = patches[textured] / norms[textured, None]
    rays = np.column_stack((pixels, np.ones(len(pixels)))) @ np.linalg.inv(K).T
    near, far = depth_range
    inverse_depths = np.linspace(1 / far, 1 / near, steps)
    # 分块避免较高分辨率或参数下的临时数组占用过多内存。
    results = []
    for target in targets:
        other = cv.imdecode(target.jpeg, cv.IMREAD_GRAYSCALE).astype(np.float32)
        relative = target.pose.relative_to(reference.pose)
        chunks = []
        for start in range(0, len(pixels), 768):
            selection = slice(start, start + 768)
            chunks.append(find_depth_matches(other, pixels[selection], patches[selection], rays[selection],
                                            inverse_depths, K, relative, valid))
        results.append([np.concatenate(items) for items in zip(*chunks)])

    (first, rho1, good1), (second, rho2, good2) = results
    good = good1 & good2 & (np.abs(rho1 - rho2) <= 0.20 * np.maximum(rho1, rho2))
    pixels = pixels[good]
    if not len(pixels):
        return None
    x, y = pixels.T
    return DepthObservations(reference.index, (targets[0].index, targets[1].index),
                             pixels.astype(np.float64), (first[good], second[good]), color[y, x])


class PointCloud:
    def __init__(self, K, limit):
        self.K = K
        self.limit = limit
        self.views = {}
        self.chunks = {}
        self.dirty = True
        self.combined = (np.empty((0, 3)), np.empty((0, 3), dtype=np.uint8))

    def add(self, observation, poses):
        if observation is None:
            return 0
        chunk = observation.points(poses, self.K)
        if not len(chunk[0]):
            return 0
        self.views[observation.reference] = observation
        self.chunks[observation.reference] = chunk
        self.dirty = True
        return len(chunk[0])

    def update_poses(self, poses):
        """回环后用修正位姿重新三角化已保存的像素对应。"""
        self.chunks = {index: obs.points(poses, self.K) for index, obs in self.views.items()}
        self.dirty = True

    def points(self):
        if not self.dirty or not self.chunks:
            return self.combined
        points, colors = (np.concatenate(items) for items in zip(*self.chunks.values()))
        if len(points):
            # 初始平移基线为 1，体素大小也按地图单位设定。
            cells = np.floor(points / 0.08).astype(np.int64)
            _, indices = np.unique(cells, axis=0, return_index=True)
            indices.sort()
            if len(indices) > self.limit:
                indices = indices[np.linspace(0, len(indices) - 1, self.limit, dtype=int)]
            points, colors = points[indices], colors[indices]
        self.combined = points, colors
        self.dirty = False
        return self.combined
