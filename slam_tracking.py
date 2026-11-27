"""单目初始化、稀疏地图跟踪和关键帧管理。"""

from dataclasses import dataclass

import cv2 as cv
import numpy as np

from monocular_pose import ratio_matches


@dataclass(frozen=True)
class Pose:
    """世界坐标到摄像机坐标的变换。"""

    R: np.ndarray
    t: np.ndarray

    @property
    def center(self):
        return -self.R.T @ self.t

    @property
    def extrinsic(self):
        return np.column_stack((self.R, self.t))

    def camera_points(self, points):
        return points @ self.R.T + self.t

    def relative_to(self, anchor):
        rotation = self.R @ anchor.R.T
        return Pose(rotation, self.t - rotation @ anchor.t)

    def compose(self, anchor):
        return Pose(self.R @ anchor.R, self.R @ anchor.t + self.t)

    def camera_to_world(self):
        matrix = np.eye(4)
        matrix[:3, :3] = self.R.T
        matrix[:3, 3] = self.center
        return matrix


@dataclass
class Features:
    pixels: np.ndarray
    descriptors: np.ndarray


@dataclass
class Keyframe:
    number: int
    time: float
    pose: Pose
    features: Features
    point_ids: np.ndarray
    jpeg: np.ndarray
    source_id: int | None = None


@dataclass
class TrackingResult:
    state: str
    pose: Pose | None = None
    inliers: int = 0
    pixels: np.ndarray | None = None
    new_keyframe: int | None = None


def project(points, K):
    homogeneous = points @ K.T
    return homogeneous[:, :2] / np.maximum(homogeneous[:, 2:], 1e-8)


def triangulate(pixels1, pixels2, pose1, pose2, K, min_angle=1.0, max_error=2.5):
    """按输入顺序返回 3D 点和有效掩膜。"""
    if not len(pixels1):
        return np.empty((0, 3)), np.empty(0, dtype=bool)
    hom = cv.triangulatePoints(K @ pose1.extrinsic, K @ pose2.extrinsic,
                               pixels1.T, pixels2.T).T
    good = np.isfinite(hom).all(axis=1) & (np.abs(hom[:, 3]) > 1e-9)
    points = np.zeros((len(hom), 3))
    points[good] = hom[good, :3] / hom[good, 3:]
    points1, points2 = pose1.camera_points(points), pose2.camera_points(points)
    good &= (points1[:, 2] > 1e-8) & (points2[:, 2] > 1e-8)
    good &= np.linalg.norm(project(points1, K) - pixels1, axis=1) <= max_error
    good &= np.linalg.norm(project(points2, K) - pixels2, axis=1) <= max_error
    rays1, rays2 = points - pose1.center, points - pose2.center
    cos = np.einsum("ij,ij->i", rays1, rays2) / np.maximum(
        np.linalg.norm(rays1, axis=1) * np.linalg.norm(rays2, axis=1), 1e-9)
    good &= cos <= np.cos(np.deg2rad(min_angle))
    return points, good


def solve_pose(points, pixels, K, minimum=15, tolerance=3.0):
    if len(points) < minimum:
        return None, np.empty(0, dtype=int)
    points, pixels = np.ascontiguousarray(points, dtype=np.float64), np.ascontiguousarray(pixels, dtype=np.float64)
    ok, r, t, inliers = cv.solvePnPRansac(
        points, pixels, K, None, iterationsCount=100,
        reprojectionError=tolerance, confidence=0.995, flags=cv.SOLVEPNP_EPNP,
    )
    if not ok or inliers is None or len(inliers) < minimum:
        return None, np.empty(0, dtype=int)
    inliers = inliers.ravel()
    r, t = cv.solvePnPRefineLM(points[inliers], pixels[inliers], K, None, r, t)
    pose = Pose(cv.Rodrigues(r)[0], t.ravel())
    camera = pose.camera_points(points[inliers])
    good = (camera[:, 2] > 0) & (np.linalg.norm(project(camera, K) - pixels[inliers], axis=1) <= tolerance)
    accepted = inliers[good]
    if len(accepted) < minimum:
        return None, np.empty(0, dtype=int)
    return pose, accepted


def matched_indices(first, second, ratio):
    matches = ratio_matches(first, second, ratio)
    return (np.fromiter((m.queryIdx for m in matches), dtype=int),
            np.fromiter((m.trainIdx for m in matches), dtype=int))


class Tracker:
    def __init__(self, K, mask, feature_count=1800, local_limit=2400, min_keyframe_gap=5):
        self.K = K
        self.mask = mask
        self.orb = cv.ORB_create(nfeatures=feature_count, fastThreshold=13)
        self.clahe = cv.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
        self.local_limit = local_limit
        self.min_keyframe_gap = min_keyframe_gap
        self.keyframes = []
        self.points = np.empty((0, 3))
        self.reference = None
        self.current_anchor = None
        self.local_ids = np.empty(0, dtype=int)
        self.local_descriptors = np.empty((0, 32), dtype=np.uint8)
        self.trajectory = []
        self.lost_count = 0
        self.previous_gray = None
        self.previous_ids = np.empty(0, dtype=int)
        self.previous_pixels = np.empty((0, 2), dtype=np.float32)

    def features(self, gray):
        keypoints, descriptors = self.orb.detectAndCompute(self.clahe.apply(gray), self.mask)
        if descriptors is None:
            return Features(np.empty((0, 2)), np.empty((0, 32), np.uint8))
        return Features(np.array([point.pt for point in keypoints]), descriptors)

    def add_keyframe(self, number, timestamp, pose, features, ids, image, source_id=None):
        ok, jpeg = cv.imencode(".jpg", image, [cv.IMWRITE_JPEG_QUALITY, 94])
        if not ok:
            raise RuntimeError("关键帧编码失败")
        self.keyframes.append(Keyframe(number, timestamp, pose, features, ids, jpeg, source_id))
        return len(self.keyframes) - 1

    def add_points(self, points):
        start = len(self.points)
        self.points = np.concatenate((self.points, points), axis=0)
        return np.arange(start, len(self.points))

    def refresh_local_map(self, anchor):
        # 连续跟踪时优先复用最新观测。重定位后也允许从历史关键帧继续。
        ids, descriptors = [], []
        for kf in reversed(self.keyframes[max(0, anchor - 4):anchor + 1]):
            good = kf.point_ids >= 0
            ids.append(kf.point_ids[good])
            descriptors.append(kf.features.descriptors[good])
        combined = np.concatenate(ids)
        _, unique = np.unique(combined, return_index=True)
        unique = np.sort(unique)[:self.local_limit]
        self.local_ids = combined[unique]
        self.local_descriptors = np.concatenate(descriptors)[unique]
        self.current_anchor = anchor

    def initialize(self, image, features, number, timestamp):
        if self.reference is None:
            if len(features.pixels) >= 80:
                self.reference = (image.copy(), features, number, timestamp)
            return TrackingResult("Move camera sideways")
        first_image, first, first_number, first_time = self.reference
        ia, ib = matched_indices(first.descriptors, features.descriptors, 0.78)
        pa, pb = first.pixels[ia], features.pixels[ib]
        if len(ia) < 35:
            if number - first_number > 45 and len(features.pixels) >= 80:
                self.reference = (image.copy(), features, number, timestamp)
            return TrackingResult("Need shared texture")
        if np.median(np.linalg.norm(pa - pb, axis=1)) < 12:
            return TrackingResult("Move camera sideways")
        E, mask = cv.findEssentialMat(pa, pb, self.K, method=cv.RANSAC, prob=0.999, threshold=1.25)
        if E is None or E.shape != (3, 3) or mask is None:
            return TrackingResult("Waiting for parallax")
        _, R, t, mask = cv.recoverPose(E, pa, pb, self.K, mask=mask)
        inliers = mask.ravel() != 0
        first_pose = Pose(np.eye(3), np.zeros(3))
        second_pose = Pose(R, t.ravel())
        points, good = triangulate(pa[inliers], pb[inliers], first_pose, second_pose, self.K, min_angle=1.25)
        if np.count_nonzero(good) < 28:
            return TrackingResult("Need more sideways motion")

        ids1 = np.full(len(first.pixels), -1, dtype=int)
        ids2 = np.full(len(features.pixels), -1, dtype=int)
        ids = self.add_points(points[good])
        ids1[ia[inliers][good]] = ids
        ids2[ib[inliers][good]] = ids
        self.add_keyframe(first_number, first_time, first_pose, first, ids1, first_image)
        self.add_keyframe(number, timestamp, second_pose, features, ids2, image, source_id=0)
        self.refresh_local_map(1)
        self.trajectory.append((first_number, first_time, 0, first_pose))
        self.record(number, timestamp, second_pose)
        self.reference = None
        return TrackingResult("Tracking", second_pose, len(ids), pb[inliers][good], 1)

    def pose_from_features(self, features, ids, descriptors):
        map_indices, frame_indices = matched_indices(descriptors, features.descriptors, 0.80)
        ids = ids[map_indices]
        pose, keep = solve_pose(self.points[ids], features.pixels[frame_indices], self.K)
        return pose, ids[keep], frame_indices[keep]

    def save_flow_tracks(self, gray, ids, pixels):
        chosen = np.linspace(0, len(ids) - 1, min(360, len(ids)), dtype=int)
        self.previous_gray = gray
        self.previous_ids = ids[chosen]
        self.previous_pixels = np.ascontiguousarray(pixels[chosen], dtype=np.float32)

    def track_flow(self, gray):
        if len(self.previous_ids) < 20:
            return None, None, None
        previous = self.previous_pixels
        current, status, _ = cv.calcOpticalFlowPyrLK(self.previous_gray, gray, previous, None,
                                                     winSize=(19, 19), maxLevel=2)
        good = status.ravel() != 0
        current, previous, ids = current[good], previous[good], self.previous_ids[good]
        if len(ids) < 20:
            return None, None, None
        backward, status, _ = cv.calcOpticalFlowPyrLK(gray, self.previous_gray, current, None,
                                                      winSize=(19, 19), maxLevel=2)
        height, width = gray.shape
        good = status.ravel() != 0
        good &= np.linalg.norm(previous - backward, axis=1) < 0.85
        good &= (current[:, 0] >= 4) & (current[:, 0] < width - 4)
        good &= (current[:, 1] >= 4) & (current[:, 1] < height - 4)
        ids, current = ids[good], current[good]
        pose, keep = solve_pose(self.points[ids], current, self.K)
        return pose, ids[keep], current[keep]

    def relocalize(self, features):
        count = len(self.keyframes)
        recent = list(range(count - 1, max(-1, count - 5), -1))
        older = np.linspace(0, max(0, count - 5), min(10, max(1, count - 4)), dtype=int)
        for index in dict.fromkeys([*recent, *older[::-1]]):
            keyframe = self.keyframes[index]
            valid = keyframe.point_ids >= 0
            pose, ids, indices = self.pose_from_features(features, keyframe.point_ids[valid],
                                                         keyframe.features.descriptors[valid])
            if pose is not None and len(ids) >= 22:
                self.refresh_local_map(index)
                return pose, ids, indices
        return None, np.empty(0, dtype=int), np.empty(0, dtype=int)

    def record(self, number, timestamp, pose):
        anchor = self.current_anchor
        self.trajectory.append((number, timestamp, anchor, pose.relative_to(self.keyframes[anchor].pose)))

    def insert_keyframe(self, number, timestamp, pose, features, ids, indices, image):
        source_id = self.current_anchor
        source = self.keyframes[source_id]
        frame_ids = np.full(len(features.pixels), -1, dtype=int)
        frame_ids[indices] = ids
        ia, ib = matched_indices(source.features.descriptors, features.descriptors, 0.78)
        unassigned = (source.point_ids[ia] < 0) & (frame_ids[ib] < 0)
        ia, ib = ia[unassigned], ib[unassigned]
        points, good = triangulate(source.features.pixels[ia], features.pixels[ib],
                                   source.pose, pose, self.K, min_angle=0.9)
        # 丢弃远离局部场景深度范围的点。它们多来自误匹配或很小的视差。
        local_depths = pose.camera_points(self.points[ids])[:, 2]
        near, far = np.percentile(local_depths, [5, 95])
        depths = pose.camera_points(points)[:, 2]
        good &= (depths >= near * 0.25) & (depths <= far * 3.0)
        accepted = np.flatnonzero(good)[:650]
        new_ids = self.add_points(points[accepted])
        source.point_ids[ia[accepted]] = new_ids
        frame_ids[ib[accepted]] = new_ids
        kf_id = self.add_keyframe(number, timestamp, pose, features, frame_ids, image, source_id)
        self.refresh_local_map(kf_id)
        return kf_id

    def process(self, image, number, timestamp, allow_mapping=True):
        gray = cv.cvtColor(image, cv.COLOR_BGR2GRAY)
        if not self.keyframes:
            result = self.initialize(image, self.features(gray), number, timestamp)
            if result.new_keyframe is not None:
                ids, pixels = self.observations(result.new_keyframe)
                self.save_flow_tracks(gray, ids, pixels)
            return result

        features = None
        pose, ids, pixels = self.track_flow(gray)
        if pose is None:
            features = self.features(gray)
            pose, ids, indices = self.pose_from_features(features, self.local_ids, self.local_descriptors)
            if pose is None:
                self.previous_ids = np.empty(0, dtype=int)
                self.lost_count += 1
                # 降低大范围搜索频率，避免丢失时阻塞视频显示。
                if self.lost_count % 4 == 1:
                    pose, ids, indices = self.relocalize(features)
                if pose is None:
                    return TrackingResult("Tracking lost - return to a mapped view")
            pixels = features.pixels[indices]
        self.lost_count = 0

        new_keyframe = None
        anchor = self.keyframes[self.current_anchor]
        if allow_mapping and number - self.keyframes[-1].number >= self.min_keyframe_gap:
            depth = np.median(pose.camera_points(self.points[ids])[:, 2])
            separation = np.linalg.norm(pose.center - anchor.pose.center) / depth
            threshold = 0.022 if len(ids) < 90 else 0.038
            if separation >= threshold and len(ids) >= 20:
                if features is None:
                    features = self.features(gray)
                    orb_pose, orb_ids, indices = self.pose_from_features(features, self.local_ids, self.local_descriptors)
                    if orb_pose is not None and len(orb_ids) >= 20:
                        pose, ids, pixels = orb_pose, orb_ids, features.pixels[indices]
                    else:
                        features = None
                if features is not None:
                    new_keyframe = self.insert_keyframe(number, timestamp, pose, features, ids, indices, image)
        flow_ids, flow_pixels = (ids, pixels) if new_keyframe is None else self.observations(new_keyframe)
        self.save_flow_tracks(gray, flow_ids, flow_pixels)
        self.record(number, timestamp, pose)
        return TrackingResult("Tracking", pose, len(ids), pixels, new_keyframe)

    def observations(self, index):
        keyframe = self.keyframes[index]
        valid = keyframe.point_ids >= 0
        return keyframe.point_ids[valid], keyframe.features.pixels[valid]

    def poses(self):
        return [keyframe.pose for keyframe in self.keyframes]
