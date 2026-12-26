#!/usr/bin/env python3
"""RTMP smoke test: loopback only, random ports.
  python3 smoke_rtmp.py
Starts server.py + rtmp_ingest.py, pushes samples/pexels-farmland-4907896.mp4
via ffmpeg at real-time speed (-re) to rtmp://127.0.0.1:<port>, then asserts
>=5 frames received and coverage growth. All children are cleaned up."""
import json
import os
import shutil
import signal
import socket
import subprocess
import sys
import threading
import time
import urllib.request

HERE = os.path.dirname(os.path.abspath(__file__))
SAMPLE = os.path.join(HERE, "samples", "pexels-farmland-4907896.mp4")
procs = []


def free_port():
    s = socket.socket()
    s.bind(("127.0.0.1", 0))
    p = s.getsockname()[1]
    s.close()
    return p


def spawn(cmd, **kw):
    p = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                         stdin=subprocess.DEVNULL, start_new_session=True, cwd=HERE, **kw)
    procs.append(p)
    return p


def cleanup():
    for p in procs:
        if p.poll() is None:
            try:
                os.killpg(p.pid, signal.SIGTERM)
            except ProcessLookupError:
                pass
    for p in procs:
        try:
            p.wait(5)
        except subprocess.TimeoutExpired:
            try:
                os.killpg(p.pid, signal.SIGKILL)
            except ProcessLookupError:
                pass
            p.wait(3)


def pump(p, name, sink, evt=None, marker=None):
    for line in iter(p.stdout.readline, b""):
        t = line.decode("utf-8", "replace").rstrip()
        sink.append(f"[{name}] {t}")
        if evt and marker and marker in t:
            evt.set()


def status(api):
    with urllib.request.urlopen(api + "/api/status", timeout=5) as r:
        return json.loads(r.read())


def main():
    ff = shutil.which("ffmpeg")
    if not ff:
        print("SKIP: ffmpeg not in PATH")
        return 2
    if not os.path.isfile(SAMPLE):
        print("SKIP: sample missing:", SAMPLE)
        return 2
    logs = []
    ok = False
    try:
        aport, rport = free_port(), free_port()
        api = f"http://127.0.0.1:{aport}"
        srv = spawn([sys.executable, "server.py", "--port", str(aport)])
        threading.Thread(target=pump, args=(srv, "server", logs), daemon=True).start()
        for _ in range(100):
            try:
                status(api)
                break
            except Exception:
                time.sleep(0.1)
        else:
            raise RuntimeError("server did not start")
        base = status(api)

        ready = threading.Event()
        ing = spawn([sys.executable, "-u", "rtmp_ingest.py", "--rtmp-host", "127.0.0.1",
                     "--rtmp-port", str(rport), "--api", api, "--start-timeout", "40",
                     "--idle-timeout", "10", "--max-seconds", "90", "--fps", "5"])
        threading.Thread(target=pump, args=(ing, "ingest", logs, ready, "listening RTMP"), daemon=True).start()
        if not ready.wait(15):
            raise RuntimeError("ingest did not reach listening state")
        time.sleep(1.0)  # let ffmpeg bind

        url = f"rtmp://127.0.0.1:{rport}/live/air3s"
        push = None
        for enc in (["-c:v", "libx264", "-preset", "ultrafast", "-tune", "zerolatency", "-pix_fmt", "yuv420p"],
                    ["-c:v", "copy"]):
            push = spawn([ff, "-hide_banner", "-loglevel", "error", "-re", "-i", SAMPLE, "-t", "40",
                          "-vf", "scale=1280:-2"] + enc[:] + ["-an", "-f", "flv", url]
                         if enc[0] != "copy" else
                         [ff, "-hide_banner", "-loglevel", "error", "-re", "-i", SAMPLE, "-t", "40",
                          "-c:v", "copy", "-an", "-f", "flv", url])
            threading.Thread(target=pump, args=(push, "push", logs), daemon=True).start()
            time.sleep(3)
            if push.poll() is None or push.returncode == 0:
                break
        deadline = time.time() + 15
        st = base
        while time.time() < deadline:
            st = status(api)
            if st["frames_in"] >= 8:
                break
            time.sleep(0.5)
        assert st["frames_in"] >= 5, f"only {st['frames_in']} frames received"
        assert st["accepted"] >= 5, st
        assert st["coverage_px"] > max(base["coverage_px"], 640 * 360), f"coverage did not grow: {st}"
        print(f"RTMP SMOKE OK frames_in={st['frames_in']} accepted={st['accepted']} "
              f"rejected={st['rejected']} coverage_px={st['coverage_px']}")
        ok = True
    except Exception as e:
        print("RTMP SMOKE FAILED:", repr(e))
        print("\n".join(logs[-40:]))
    finally:
        cleanup()
        alive = [p.pid for p in procs if p.poll() is None]
        if alive:
            print("WARNING: children still alive:", alive)
            ok = False
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
