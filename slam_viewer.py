"""在一个 OpenCV 窗口中显示摄像头画面和可旋转的三维点云。"""

import cv2 as cv
import numpy as np


def text(image, value, position, color=(230, 234, 238), scale=0.55):
    cv.putText(image, value, position, cv.FONT_HERSHEY_SIMPLEX, scale, color, 1, cv.LINE_AA)


class Viewer:
    title = "Monocular Semi-Dense SLAM"
    panel_width = 620
    panel_height = 385

    def __init__(self):
        self.yaw = -0.48
        self.pitch = 0.53
        self.zoom = 1.0
        self.orbit = None
        self.cache = None
        self.next_render = 0.0
        cv.namedWindow(self.title, cv.WINDOW_NORMAL)
        cv.resizeWindow(self.title, 2 * self.panel_width, self.panel_height + 64)

    def render_map(self, points, colors, trail):
        width, height = self.panel_width, self.panel_height
        panel = np.full((height, width, 3), (31, 26, 23), dtype=np.uint8)
        if not len(points) and not len(trail):
            text(panel, "The map appears after camera initialization.", (24, height // 2))
            return panel

        basis = points if len(points) else trail
        low, high = np.percentile(basis, [4, 96], axis=0)
        center = (low + high) / 2
        extent = max(float(np.linalg.norm(high - low)), 0.4)
        rotation = cv.Rodrigues(np.array([self.pitch, self.yaw, 0.0]))[0]
        camera_distance = extent * 1.75
        focal = min(width, height) * 1.4 * self.zoom

        def to_view(world):
            view = (world - center) @ rotation.T
            z = view[:, 2] + camera_distance
            uv = (focal * view[:, :2] / np.maximum(z[:, None], 0.05)) + [width / 2, height / 2]
            on_screen = (z > 0.05) & (uv[:, 0] >= 0) & (uv[:, 0] < width)
            on_screen &= (uv[:, 1] >= 0) & (uv[:, 1] < height)
            return uv, z, on_screen

        if len(points):
            uv, z, good = to_view(points)
            xy = uv[good].astype(np.int32)
            # 同一绘制像素保留距离观察者最近的点。
            order = np.argsort(z[good])
            flat = xy[:, 1] * width + xy[:, 0]
            _, first = np.unique(flat[order], return_index=True)
            visible = order[first]
            panel[xy[visible, 1], xy[visible, 0]] = np.maximum(colors[good][visible], 75)

        if len(trail):
            uv, _, good = to_view(trail)
            for k in np.flatnonzero(good[:-1] & good[1:]):
                cv.line(panel, tuple(uv[k].astype(int)), tuple(uv[k + 1].astype(int)), (220, 195, 60), 1, cv.LINE_AA)
            if good[-1]:
                cv.circle(panel, tuple(uv[-1].astype(int)), 5, (80, 235, 255), -1, cv.LINE_AA)
        text(panel, f"Semi-dense points {len(points):,}", (14, 23))
        return panel

    def draw(self, image, tracking, tracker, cloud, fps, now, loop_busy):
        source_height, source_width = image.shape[:2]
        width, height = self.panel_width, self.panel_height
        scale = min(width / source_width, height / source_height)
        resized = cv.resize(image, (round(source_width * scale), round(source_height * scale)), interpolation=cv.INTER_AREA)
        x, y = (width - resized.shape[1]) // 2, (height - resized.shape[0]) // 2

        canvas = np.full((height + 64, width * 2, 3), (28, 25, 24), dtype=np.uint8)
        left = canvas[33:33 + height, :width]
        left[y:y + resized.shape[0], x:x + resized.shape[1]] = resized
        if tracking.pixels is not None:
            for point in tracking.pixels[::max(1, len(tracking.pixels) // 150)]:
                uv = tuple(np.rint(point * scale + [x, y]).astype(int))
                cv.circle(left, uv, 2, (64, 225, 105), -1, cv.LINE_AA)

        if now >= self.next_render or self.cache is None:
            points, colors = cloud.points()
            trail = np.array([relative.compose(tracker.keyframes[anchor].pose).center
                              for _, _, anchor, relative in tracker.trajectory[-400:]])
            self.cache = self.render_map(points, colors, trail)
            self.next_render = now + 0.10
        canvas[33:33 + height, width:] = self.cache
        text(canvas, "LIVE CAMERA", (14, 22))
        text(canvas, "3D MAP AND CAMERA TRAJECTORY", (width + 14, 22))
        bottom = height + 54
        state = tracking.state + ("  |  Global BA running" if loop_busy else "")
        text(canvas, f"{state}  |  {fps:.1f} FPS  |  Inliers {tracking.inliers}", (14, bottom), scale=0.48)
        text(canvas, "A/D/W/S orbit  |  +/- zoom  |  Q/Esc quit", (width + 14, bottom), scale=0.48)
        cv.imshow(self.title, canvas)

    def keep_open(self):
        key = cv.waitKey(1) & 0xFF
        if key in (27, ord("q"), ord("Q")):
            return False
        if key in (ord("a"), ord("d"), ord("w"), ord("s"), ord("+"), ord("="), ord("-")):
            self.yaw += 0.14 * ((key == ord("d")) - (key == ord("a")))
            self.pitch += 0.14 * ((key == ord("s")) - (key == ord("w")))
            if key in (ord("+"), ord("="), ord("-")):
                self.zoom = float(np.clip(self.zoom * (0.85 if key == ord("-") else 1.18), 0.35, 4.0))
            self.next_render = 0.0
        try:
            return cv.getWindowProperty(self.title, cv.WND_PROP_VISIBLE) >= 1
        except cv.error:
            return False

    def close(self):
        cv.destroyAllWindows()
