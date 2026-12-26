"""Smoke test: python test_smoke.py"""
import numpy as np
from stitcher import LiveMapStitcher
from synthetic import make_scene


def test_translation_and_coverage():
    scene = make_scene()
    st = LiveMapStitcher()
    f0 = scene[100:580, 100:740]
    f1 = scene[100 + 20:580 + 20, 100 + 60:740 + 60]  # known shift dx=60, dy=20
    st.add_frame(f0)
    c0 = st.coverage_px()
    prev_T = st.prev_to_canvas.copy()
    r = st.add_frame(f1)
    assert r["last"] == "ok", r
    T = st.prev_to_canvas
    dx, dy = T[0, 2] - prev_T[0, 2], T[1, 2] - prev_T[1, 2]
    assert abs(dx - 60) < 2 and abs(dy - 20) < 2, (dx, dy)
    assert st.coverage_px() > c0, "coverage must grow"
    # more frames keep growing
    c1 = st.coverage_px()
    st.add_frame(scene[160:640, 220:860])
    assert st.coverage_px() > c1


def test_low_texture_reject():
    st = LiveMapStitcher()
    flat = np.full((480, 640, 3), 128, np.uint8)
    r = st.add_frame(flat)
    assert r["last"].startswith("rejected") and r["coverage_px"] == 0, r
    # also reject mid-stream
    scene = make_scene()
    st.add_frame(scene[100:580, 100:740])
    c = st.coverage_px()
    r = st.add_frame(flat)
    assert r["last"].startswith("rejected") and st.coverage_px() == c, r


if __name__ == "__main__":
    test_translation_and_coverage()
    test_low_texture_reject()
    print("SMOKE OK")
