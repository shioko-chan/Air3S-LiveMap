"""Procedural stylized aerial map (fields, roads, river, houses) + moving crops.
No downloads; fully generated with NumPy/OpenCV."""
import cv2
import numpy as np


def _noise(rng, h, w, cell):
    small = rng.random((h // cell + 2, w // cell + 2)).astype(np.float32)
    return cv2.resize(small, (w, h), interpolation=cv2.INTER_CUBIC)


def make_scene(w=2400, h=1600, seed=0):
    rng = np.random.default_rng(seed)
    # --- fields: blocky patches with per-patch colour + row stripes
    pid = (_noise(rng, h, w, 160) * 6).astype(np.int32) * 7 + \
          (_noise(rng, h, w, 90) * 5).astype(np.int32)
    pal = np.array([[60, 140, 70], [80, 170, 95], [50, 110, 150], [70, 150, 190],
                    [60, 95, 130], [90, 175, 140], [45, 120, 85], [110, 190, 200]], np.float32)
    col = pal[(pid.astype(np.int64) * 2654435761 % 8 + 8) % 8]
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    ang = (pid % 4) * 0.7
    stripes = np.sin((xx * np.cos(ang) + yy * np.sin(ang)) * (0.5 + (pid % 3) * 0.25))
    img = col * (0.85 + 0.15 * stripes[..., None])
    img *= 0.8 + 0.4 * _noise(rng, h, w, 24)[..., None]          # mid-frequency mottling
    img += rng.normal(0, 14, (h, w, 1))                          # grain
    img = np.clip(img, 0, 255).astype(np.uint8)
    # --- river: thick meandering polyline with banks
    xs = np.linspace(-50, w + 50, 120)
    ys = h * 0.55 + 260 * np.sin(xs / 380 + 1.0) + 90 * np.sin(xs / 110)
    pts = np.stack([xs, ys], 1).astype(np.int32).reshape(-1, 1, 2)
    cv2.polylines(img, [pts], False, (110, 150, 120), 70, cv2.LINE_AA)
    cv2.polylines(img, [pts], False, (170, 110, 40), 52, cv2.LINE_AA)
    cv2.polylines(img, [pts], False, (200, 140, 60), 34, cv2.LINE_AA)
    # --- roads: grid-ish with diagonals, dashed centre lines
    def road(p, q, wd):
        cv2.line(img, p, q, (90, 90, 95), wd, cv2.LINE_AA)
        cv2.line(img, p, q, (200, 205, 210), 2, cv2.LINE_AA)
    for x in range(180, w, 420):
        road((x + int(rng.integers(-60, 60)), 0), (x + int(rng.integers(-200, 200)), h), 14)
    for y in range(140, h, 360):
        road((0, y + int(rng.integers(-40, 40))), (w, y + int(rng.integers(-120, 120))), 12)
    for _ in range(10):
        road((int(rng.integers(0, w)), int(rng.integers(0, h))),
             (int(rng.integers(0, w)), int(rng.integers(0, h))), 8)
    # --- houses: roofs with shadow, clustered
    for _ in range(26):
        cx, cy = int(rng.integers(60, w - 60)), int(rng.integers(60, h - 60))
        for _ in range(int(rng.integers(8, 24))):
            x = cx + int(rng.normal(0, 70)); y = cy + int(rng.normal(0, 55))
            bw, bh = int(rng.integers(10, 26)), int(rng.integers(10, 22))
            roof = tuple(int(v) for v in rng.choice(
                [[60, 60, 200], [70, 90, 220], [200, 200, 205], [90, 140, 230], [50, 50, 60]]))
            cv2.rectangle(img, (x + 4, y + 4), (x + bw + 4, y + bh + 4), (25, 30, 30), -1)
            cv2.rectangle(img, (x, y), (x + bw, y + bh), roof, -1)
            cv2.line(img, (x, y + bh // 2), (x + bw, y + bh // 2), (30, 30, 40), 1)
    # --- trees: many small dark blobs (high-frequency features)
    for _ in range(2600):
        p = (int(rng.integers(0, w)), int(rng.integers(0, h)))
        g = int(rng.integers(60, 130))
        cv2.circle(img, p, int(rng.integers(2, 6)), (20, g, 25), -1, cv2.LINE_AA)
    # --- soft vignette-free light noise to keep texture everywhere
    img = cv2.add(img, rng.integers(0, 12, (h, w, 3), dtype=np.uint8))
    return img


def crop_at(scene, i, n=40, size=(640, 480), step=(18, 9), start=(100, 100)):
    """i-th crop along a gently wavy scan path. Returns (frame, (x, y))."""
    cw, ch = size
    H, W = scene.shape[:2]
    x = min(start[0] + i * step[0], W - cw)
    y = start[1] + int(i * step[1] + 30 * np.sin(i / 5.0))
    y = max(0, min(y, H - ch))
    return scene[y:y + ch, x:x + cw].copy(), (x, y)


def crop_path(scene, n=40, **kw):
    for i in range(n):
        yield crop_at(scene, i, n, **kw)
