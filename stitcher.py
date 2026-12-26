"""Incremental ORB + robust affine stitcher into a growing mask canvas."""
import threading
import cv2
import numpy as np


class LiveMapStitcher:
    def __init__(self, canvas=4096, work_width=640, nfeatures=1500,
                 min_matches=15, min_inliers=12, min_inlier_ratio=0.35):
        self.canvas_size = canvas
        self.work_width = work_width
        self.min_matches = min_matches
        self.min_inliers = min_inliers
        self.min_inlier_ratio = min_inlier_ratio
        self.orb = cv2.ORB_create(nfeatures=nfeatures, fastThreshold=10)
        self.bf = cv2.BFMatcher(cv2.NORM_HAMMING)
        self.lock = threading.RLock()
        self.reset()

    def reset(self):
        with self.lock:
            s = self.canvas_size
            self.epoch = getattr(self, "epoch", 0) + 1
            self.last_corners = None
            self.canvas = np.zeros((s, s, 3), np.uint8)
            self.mask = np.zeros((s, s), np.uint8)
            self.prev_kp = None      # keypoints (frame coords) of reference frame
            self.prev_des = None
            self.prev_to_canvas = None  # 3x3 affine: ref frame -> canvas
            self.frames_in = 0
            self.frames_accepted = 0
            self.frames_rejected = 0
            self.last_status = "idle"
            self.last_inliers = 0
            self.last_keypoints = 0

    def _prep(self, bgr):
        h, w = bgr.shape[:2]
        if w != self.work_width:
            sc = self.work_width / w
            bgr = cv2.resize(bgr, (self.work_width, max(1, int(h * sc))),
                             interpolation=cv2.INTER_AREA)
        return bgr

    def _estimate(self, kp, des):
        """Affine from current frame -> previous reference frame."""
        if self.prev_des is None or des is None or len(des) < self.min_matches:
            return None, 0, "low_texture"
        knn = self.bf.knnMatch(des, self.prev_des, k=2)
        good = [m[0] for m in knn if len(m) == 2 and m[0].distance < 0.75 * m[1].distance]
        if len(good) < self.min_matches:
            return None, len(good), "few_matches"
        src = np.float32([kp[m.queryIdx].pt for m in good])
        dst = np.float32([self.prev_kp[m.trainIdx].pt for m in good])
        M, inl = cv2.estimateAffinePartial2D(
            src, dst, method=cv2.RANSAC, ransacReprojThreshold=3.0,
            maxIters=2000, confidence=0.99)
        if M is None:
            return None, 0, "ransac_failed"
        n = int(inl.sum())
        if n < self.min_inliers or n / len(good) < self.min_inlier_ratio:
            return None, n, "few_inliers"
        sc = float(np.hypot(M[0, 0], M[1, 0]))
        if not 0.7 < sc < 1.4:
            return None, n, "bad_scale"
        return M, n, "ok"

    def add_frame(self, bgr, epoch=None):
        """Returns status dict, or None if `epoch` is stale (map was reset)."""
        with self.lock:
            if epoch is not None and epoch != self.epoch:
                return None
            self.frames_in += 1
            img = self._prep(bgr)
            h, w = img.shape[:2]
            gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
            kp, des = self.orb.detectAndCompute(gray, None)
            self.last_keypoints = len(kp) if kp else 0

            if self.prev_to_canvas is None:
                if des is None or len(kp) < self.min_matches:
                    return self._reject("low_texture")
                T = np.eye(3)
                T[0, 2] = (self.canvas_size - w) / 2
                T[1, 2] = (self.canvas_size - h) / 2
                self._paint(img, T)
                self._set_ref(kp, des, T)
                return self._accept("init", 0)

            M, n, why = self._estimate(kp, des)
            self.last_inliers = n
            if M is None:
                return self._reject(why)
            A = np.vstack([M, [0, 0, 1]])
            T = self.prev_to_canvas @ A
            # reject if frame would land outside canvas
            corners = np.float32([[0, 0], [w, 0], [w, h], [0, h]]).reshape(-1, 1, 2)
            c = cv2.perspectiveTransform(corners, T)
            if c.min() < 0 or c.max() >= self.canvas_size:
                return self._reject("canvas_edge")
            self._paint(img, T)
            self._set_ref(kp, des, T)
            return self._accept("ok", n)

    def _set_ref(self, kp, des, T):
        self.prev_kp, self.prev_des, self.prev_to_canvas = kp, des, T

    def _paint(self, img, T):
        h, w = img.shape[:2]
        S = self.canvas_size
        M = T[:2]
        self.last_corners = cv2.perspectiveTransform(
            np.float32([[0, 0], [w, 0], [w, h], [0, h]]).reshape(-1, 1, 2), T
        ).reshape(-1, 2)
        warped = cv2.warpAffine(img, M, (S, S), flags=cv2.INTER_LINEAR)
        fm = cv2.warpAffine(np.full((h, w), 255, np.uint8), M, (S, S), flags=cv2.INTER_NEAREST)
        # only fill new area (keeps map stable, cheap); erode seam
        fm = cv2.erode(fm, np.ones((3, 3), np.uint8))
        new = (fm > 0) & (self.mask == 0)
        self.canvas[new] = warped[new]
        self.mask[new] = 255

    def _accept(self, status, n):
        self.frames_accepted += 1
        self.last_status = status
        self.last_inliers = n
        return self.status()

    def _reject(self, why):
        self.frames_rejected += 1
        self.last_status = "rejected:" + why
        return self.status()

    def coverage_px(self):
        return int(np.count_nonzero(self.mask))

    def status(self):
        with self.lock:
            return {
                "epoch": self.epoch,
                "frames_in": self.frames_in,
                "accepted": self.frames_accepted,
                "rejected": self.frames_rejected,
                "last": self.last_status,
                "inliers": self.last_inliers,
                "keypoints": self.last_keypoints,
                "coverage_px": self.coverage_px(),
                "bbox": self.bbox(),
            }

    def bbox(self):
        ys, xs = np.nonzero(self.mask)
        if len(xs) == 0:
            return None
        return [int(xs.min()), int(ys.min()), int(xs.max()) + 1, int(ys.max()) + 1]

    def render(self, max_side=1200):
        """Cropped map as BGR image (None if empty)."""
        with self.lock:
            b = self.bbox()
            if b is None:
                return None
            x0, y0, x1, y1 = b
            crop = self.canvas[y0:y1, x0:x1].copy()
            corners = None if self.last_corners is None else self.last_corners.copy()
        if corners is not None:  # cyan highlight of the newest frame footprint
            poly = np.round(corners - [x0, y0]).astype(np.int32).reshape(-1, 1, 2)
            ov = crop.copy()
            cv2.fillPoly(ov, [poly], (255, 255, 0))
            crop = cv2.addWeighted(ov, 0.18, crop, 0.82, 0)
            cv2.polylines(crop, [poly], True, (255, 255, 0), 4, cv2.LINE_AA)
        h, w = crop.shape[:2]
        sc = min(1.0, max_side / max(h, w))
        if sc < 1.0:
            crop = cv2.resize(crop, (int(w * sc), int(h * sc)), interpolation=cv2.INTER_AREA)
        return crop
