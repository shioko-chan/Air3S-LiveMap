"""Air3S LiveMap local HTTP backend (stdlib http.server + OpenCV + NumPy).

Binds to loopback only (default 127.0.0.1:18774); refuses non-loopback hosts.
Endpoints:
  GET  /                      UI
  POST /api/frame             body = JPEG (<= 4 MiB, <= 4096 px/side); optional
                              header X-Epoch (stale epoch after reset -> 409)
  GET  /api/status            status JSON (includes epoch)
  GET  /api/map.jpg           stitched map with cyan footprint of newest frame
  GET  /api/preview.jpg       last submitted frame
  POST /api/reset             clears map, bumps epoch
  GET  /api/synthetic/info    {"n": frames}
  GET  /api/synthetic/frame?i=N   i-th synthetic crop (JPEG); the browser then
                              POSTs it to /api/frame, same pipeline as video.
Input boundary: HTTP JPEG frames only. RTMP / real aircraft: not implemented.
"""
import argparse
import json
import os
import sys
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from urllib.parse import urlparse, parse_qs

import cv2
import numpy as np

from stitcher import LiveMapStitcher
from synthetic import make_scene, crop_at

HERE = os.path.dirname(os.path.abspath(__file__))
DEFAULT_PORT = 18774
MAX_BODY = 4 * 1024 * 1024
MAX_SIDE, MIN_SIDE = 4096, 32
SYN_N = 40
LOOPBACK = {"127.0.0.1", "localhost", "::1"}

ST = LiveMapStitcher()
LAST = {"jpg": None}
_scene = {"img": None}
_scene_lock = threading.Lock()
PORT = DEFAULT_PORT


def enc(img, q=85):
    ok, buf = cv2.imencode(".jpg", img, [cv2.IMWRITE_JPEG_QUALITY, q])
    return buf.tobytes()


def scene():
    with _scene_lock:
        if _scene["img"] is None:
            _scene["img"] = make_scene()
        return _scene["img"]


class Bad(Exception):
    def __init__(self, code, msg):
        self.code, self.msg = code, msg


def decode_jpeg(body):
    if not body:
        raise Bad(400, "empty body")
    if body[:3] != b"\xff\xd8\xff":
        raise Bad(415, "not a JPEG (missing FFD8FF magic)")
    img = cv2.imdecode(np.frombuffer(body, np.uint8), cv2.IMREAD_COLOR)
    if img is None:
        raise Bad(400, "JPEG decode failed")
    h, w = img.shape[:2]
    if not (MIN_SIDE <= w <= MAX_SIDE and MIN_SIDE <= h <= MAX_SIDE):
        raise Bad(413, f"image {w}x{h} outside {MIN_SIDE}..{MAX_SIDE} px per side")
    return img


class H(BaseHTTPRequestHandler):
    def log_message(self, *a):
        pass

    def _send(self, code, body, ctype="application/json"):
        self.send_response(code)
        self.send_header("Content-Type", ctype)
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        self.send_header("X-Content-Type-Options", "nosniff")
        self.end_headers()
        self.wfile.write(body)

    def _json(self, obj, code=200):
        self._send(code, json.dumps(obj).encode())

    def _guard(self):
        """DNS-rebinding / cross-site guard. Returns True if request is OK."""
        host = (self.headers.get("Host") or "").rsplit(":", 1)[0].strip("[]")
        if host not in LOOPBACK:
            self._json({"error": "forbidden host"}, 403)
            return False
        org = self.headers.get("Origin")
        if org:
            oh = urlparse(org).hostname or ""
            if oh not in LOOPBACK:
                self._json({"error": "forbidden origin"}, 403)
                return False
        return True

    def do_GET(self):
        if not self._guard():
            return
        u = urlparse(self.path)
        p = u.path
        if p in ("/", "/index.html"):
            with open(os.path.join(HERE, "index.html"), "rb") as f:
                self._send(200, f.read(), "text/html; charset=utf-8")
        elif p == "/api/status":
            self._json(ST.status())
        elif p == "/api/map.jpg":
            m = ST.render()
            self._send(200, enc(m, 88), "image/jpeg") if m is not None else self._send(204, b"", "image/jpeg")
        elif p == "/api/preview.jpg":
            j = LAST["jpg"]
            self._send(200, j, "image/jpeg") if j else self._send(204, b"", "image/jpeg")
        elif p == "/api/synthetic/info":
            self._json({"n": SYN_N})
        elif p == "/api/synthetic/frame":
            try:
                i = int(parse_qs(u.query).get("i", ["0"])[0])
            except ValueError:
                return self._json({"error": "bad i"}, 400)
            if not 0 <= i < SYN_N:
                return self._json({"error": "i out of range"}, 400)
            frame, _ = crop_at(scene(), i, SYN_N)
            self._send(200, enc(frame), "image/jpeg")
        else:
            self._send(404, b"not found", "text/plain")

    def do_POST(self):
        if not self._guard():
            return
        p = urlparse(self.path).path
        if p == "/api/frame":
            cl = self.headers.get("Content-Length")
            if cl is None or not cl.isdigit():
                return self._json({"error": "Content-Length required"}, 411)
            n = int(cl)
            if n > MAX_BODY:
                return self._json({"error": f"body > {MAX_BODY} bytes"}, 413)
            body = self.rfile.read(n)
            try:
                img = decode_jpeg(body)
            except Bad as e:
                return self._json({"error": e.msg}, e.code)
            ep = self.headers.get("X-Epoch")
            if ep is not None and not ep.lstrip("-").isdigit():
                return self._json({"error": "bad X-Epoch"}, 400)
            res = ST.add_frame(img, int(ep) if ep is not None else None)
            if res is None:
                return self._json({"error": "stale epoch (map was reset)"}, 409)
            LAST["jpg"] = body
            self._json(res)
        elif p == "/api/reset":
            n = int(self.headers.get("Content-Length") or 0)
            if 0 < n <= 1024:
                self.rfile.read(n)
            ST.reset()
            LAST["jpg"] = None
            self._json(ST.status())
        else:
            self._send(404, b"not found", "text/plain")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--host", default="127.0.0.1", help="loopback only")
    ap.add_argument("--port", type=int, default=DEFAULT_PORT)
    a = ap.parse_args()
    if a.host not in LOOPBACK:
        sys.exit(f"refusing to bind {a.host!r}: LiveMap is localhost-only (no public exposure)")
    srv = ThreadingHTTPServer((a.host, a.port), H)
    print(f"Air3S LiveMap on http://{a.host}:{a.port}  (localhost only)")
    try:
        srv.serve_forever()
    except KeyboardInterrupt:
        pass


if __name__ == "__main__":
    main()
