#!/usr/bin/env python3
"""RTMP ingest for Air3S LiveMap (stdlib only; needs the `ffmpeg` binary).

ffmpeg acts as a one-shot RTMP *server* (-listen 1), receives the DJI Fly
push, drops audio, samples frames, emits MJPEG on a pipe. We cut JPEGs out of
the pipe and POST the NEWEST one to the loopback LiveMap API (/api/frame).

Safety boundary:
  * RTMP listen host: default 127.0.0.1. Only loopback or an explicitly given
    private IPv4 (10/8, 172.16/12, 192.168/16) is accepted; 0.0.0.0, public,
    link-local, multicast and IPv6 are refused.
  * API target must be loopback (http://127.0.0.1:18774 by default).
  * Plain RTMP is NOT authenticated or encrypted; the stream key in the URL is
    only a path, not a secret. Use a trusted LAN only.
  * No port forwarding / firewall / system network changes are made.
"""
import argparse
import http.client
import ipaddress
import json
import os
import shutil
import signal
import subprocess
import sys
import threading
import time
from urllib.parse import urlparse

DEFAULT_RTMP_PORT = 11935
DEFAULT_API = "http://127.0.0.1:18774"
MAX_JPEG = 4 * 1024 * 1024
STOP = threading.Event()


def log(msg):
    print(time.strftime("%H:%M:%S"), "[rtmp_ingest]", msg, flush=True)


def check_rtmp_host(s):
    try:
        ip = ipaddress.ip_address(s)
    except ValueError:
        sys.exit(f"--rtmp-host must be an IPv4 literal, got {s!r}")
    if ip.version != 4:
        sys.exit("only IPv4 supported for RTMP listen host")
    if ip.is_unspecified or ip.is_multicast or ip.is_link_local or ip.is_reserved:
        sys.exit(f"refusing RTMP listen on {s} (unspecified/multicast/link-local/reserved)")
    if not ip.is_private:  # includes loopback
        sys.exit(f"refusing RTMP listen on public address {s}; use 127.0.0.1 or a private LAN IPv4")
    return s


def check_api(url):
    u = urlparse(url)
    if u.scheme != "http" or (u.hostname or "") not in ("127.0.0.1", "localhost", "::1"):
        sys.exit("--api must be http://<loopback>:<port>")
    return u.hostname, u.port or 80


class Latest:
    """Single slot: newest frame wins, older unsent frames count as dropped."""
    def __init__(self):
        self.cond = threading.Condition()
        self.frame = None
        self.dropped = 0

    def put(self, b):
        with self.cond:
            if self.frame is not None:
                self.dropped += 1
            self.frame = b
            self.cond.notify()

    def get(self, timeout=0.5):
        with self.cond:
            self.cond.wait_for(lambda: self.frame is not None or STOP.is_set(), timeout)
            b, self.frame = self.frame, None
            return b


class Api:
    def __init__(self, host, port):
        self.host, self.port = host, port
        self.epoch = None

    def _req(self, method, path, body=None, headers=None):
        c = http.client.HTTPConnection(self.host, self.port, timeout=10)
        try:
            c.request(method, path, body=body, headers=headers or {})
            r = c.getresponse()
            return r.status, r.read()
        finally:
            c.close()

    def refresh_epoch(self):
        st, data = self._req("GET", "/api/status")
        if st != 200:
            raise RuntimeError(f"status HTTP {st}")
        self.epoch = json.loads(data)["epoch"]
        return json.loads(data)

    def post(self, jpg):
        h = {"Content-Type": "image/jpeg"}
        if self.epoch is not None:
            h["X-Epoch"] = str(self.epoch)
        return self._req("POST", "/api/frame", jpg, h)


class Stats:
    def __init__(self):
        self.read = self.posted = self.rejected = self.stale = self.errors = 0
        self.first = None
        self.last = None


def reader(proc, latest, stats):
    """Cut JPEGs (SOI..EOI) out of ffmpeg stdout."""
    buf = bytearray()
    fd = proc.stdout.fileno()
    while not STOP.is_set():
        try:
            chunk = os.read(fd, 65536)
        except OSError:
            break
        if not chunk:
            break
        buf += chunk
        while True:
            s = buf.find(b"\xff\xd8\xff")
            if s < 0:
                del buf[:-2]
                break
            e = buf.find(b"\xff\xd9", s + 3)
            if e < 0:
                if len(buf) - s > MAX_JPEG:
                    log("oversized partial JPEG, resync")
                    del buf[:s + 3]
                    continue
                del buf[:s]
                break
            jpg = bytes(buf[s:e + 2])
            del buf[:e + 2]
            stats.read += 1
            now = time.time()
            stats.first = stats.first or now
            stats.last = now
            if len(jpg) <= MAX_JPEG:
                latest.put(jpg)
    STOP_READER.set()


STOP_READER = threading.Event()


def stderr_drain(proc):
    for line in iter(proc.stderr.readline, b""):
        t = line.decode("utf-8", "replace").rstrip()
        if t:
            log("ffmpeg: " + t[:300])


def poster(api, latest, stats):
    while not STOP.is_set() and not (STOP_READER.is_set() and latest.frame is None):
        jpg = latest.get()
        if jpg is None:
            continue
        try:
            st, data = api.post(jpg)
        except Exception as e:
            stats.errors += 1
            log(f"API unreachable: {e}")
            time.sleep(1)
            continue
        if st == 200:
            stats.posted += 1
        elif st == 409:  # map was reset: adopt new epoch, drop this stale frame
            stats.stale += 1
            try:
                api.refresh_epoch()
                log(f"map reset detected, new epoch {api.epoch}")
            except Exception as e:
                log(f"epoch refresh failed: {e}")
        else:
            stats.rejected += 1
            log(f"API rejected frame HTTP {st}: {data[:120]!r}")


def kill_proc(proc):
    if proc.poll() is not None:
        return
    try:
        os.killpg(proc.pid, signal.SIGTERM)
    except (ProcessLookupError, PermissionError):
        pass
    try:
        proc.wait(3)
    except subprocess.TimeoutExpired:
        try:
            os.killpg(proc.pid, signal.SIGKILL)
        except (ProcessLookupError, PermissionError):
            pass
        proc.wait(3)


def run_session(a, api):
    url = f"rtmp://{a.rtmp_host}:{a.rtmp_port}/{a.app}/{a.key}"
    cmd = [a.ffmpeg, "-hide_banner", "-loglevel", "warning",
           "-analyzeduration", "350000", "-probesize", "65536",
           "-flags", "low_delay", "-listen", "1", "-i", url,
           "-an",
           "-vf", f"fps={a.fps},scale=min({a.width}\\,iw):-2",
           "-c:v", "mjpeg", "-pix_fmt", "yuvj420p", "-threads:v", "1", "-q:v", str(a.quality), "-f", "image2pipe", "pipe:1"]
    log(f"listening RTMP (ffmpeg server) at {url}  [plain RTMP: no auth, no encryption]")
    log(f"waiting up to {a.start_timeout}s for the publisher; Ctrl-C to quit")
    proc = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE,
                            stdin=subprocess.DEVNULL, start_new_session=True)
    STOP_READER.clear()
    latest, stats = Latest(), Stats()
    ths = [threading.Thread(target=reader, args=(proc, latest, stats), daemon=True),
           threading.Thread(target=stderr_drain, args=(proc,), daemon=True),
           threading.Thread(target=poster, args=(api, latest, stats), daemon=True)]
    for t in ths:
        t.start()
    t0 = time.time()
    last_report = t0
    why = "ended"
    try:
        while not STOP.is_set():
            time.sleep(0.2)
            now = time.time()
            if proc.poll() is not None:
                why = f"ffmpeg exited code {proc.returncode}"
                break
            if stats.first is None and now - t0 > a.start_timeout:
                why = f"no publisher/frames within {a.start_timeout}s"
                break
            if stats.last and now - stats.last > a.idle_timeout:
                why = f"no frames for {a.idle_timeout}s"
                break
            if a.max_seconds and now - t0 > a.max_seconds:
                why = "max-seconds reached"
                break
            if now - last_report >= 5:
                last_report = now
                log(f"frames read={stats.read} posted={stats.posted} dropped(stale)={latest.dropped} "
                    f"http_rejected={stats.rejected} epoch_stale={stats.stale}")
        else:
            why = "interrupted"
    finally:
        kill_proc(proc)
        for t in ths:
            t.join(2)
    log(f"session over: {why}; read={stats.read} posted={stats.posted} "
        f"dropped={latest.dropped} rejected={stats.rejected}")
    return stats


def main():
    ap = argparse.ArgumentParser(description="DJI Fly RTMP -> LiveMap /api/frame")
    ap.add_argument("--rtmp-host", default="127.0.0.1",
                    help="loopback or explicit private LAN IPv4 (never 0.0.0.0)")
    ap.add_argument("--rtmp-port", type=int, default=DEFAULT_RTMP_PORT)
    ap.add_argument("--app", default="live")
    ap.add_argument("--key", default="air3s")
    ap.add_argument("--api", default=DEFAULT_API)
    ap.add_argument("--fps", type=float, default=3.0, help="sampled frames/s")
    ap.add_argument("--width", type=int, default=960)
    ap.add_argument("--quality", type=int, default=4, help="mjpeg -q:v (2 best..31)")
    ap.add_argument("--start-timeout", type=float, default=120)
    ap.add_argument("--idle-timeout", type=float, default=15)
    ap.add_argument("--max-seconds", type=float, default=0, help="0 = unlimited")
    ap.add_argument("--loop", action="store_true", help="re-listen after a session ends")
    ap.add_argument("--ffmpeg", default="ffmpeg")
    a = ap.parse_args()

    check_rtmp_host(a.rtmp_host)
    if not (1024 <= a.rtmp_port <= 65535):
        sys.exit("--rtmp-port must be 1024..65535")
    if not 0.1 <= a.fps <= 30 or not 64 <= a.width <= 4096:
        sys.exit("bad --fps/--width")
    if any(c in (a.app + a.key) for c in " /?#\\"):
        sys.exit("--app/--key must not contain spaces or / ? # \\")
    a.ffmpeg = shutil.which(a.ffmpeg)
    if not a.ffmpeg:
        sys.exit("ffmpeg not found in PATH (NixOS: nix-shell -p ffmpeg ...)")
    host, port = check_api(a.api)
    api = Api(host, port)
    try:
        api.refresh_epoch()
    except Exception as e:
        log(f"LiveMap API not reachable at {a.api}: {e} (start server.py first)")
        sys.exit(3)
    log(f"API ok, epoch {api.epoch}")
    for s in (signal.SIGINT, signal.SIGTERM):
        signal.signal(s, lambda *_: STOP.set())
    while not STOP.is_set():
        st = run_session(a, api)
        if not a.loop:
            break
        time.sleep(1)
    sys.exit(0)


if __name__ == "__main__":
    main()
