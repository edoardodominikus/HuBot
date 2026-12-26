"""Offline timing of the wrist vision calls on saved frames of run 20261216-141706 (CPU only, no motors)."""
import sys, json, time, cProfile, pstats, io, numpy as np, cv2
sys.dont_write_bytecode = True
SB = "/mnt/hdd/mahjongbot/calib_logs/speed/sandbox"; sys.path[:0] = [SB, SB + "/scripts"]
from real_arm_model import RealArmModel, fit_tile_wrist
from scripts import layout_register as lr
RUN = "/mnt/hdd/mahjongbot/grasp_runs/20261216-141706-grasp/"
ev = json.load(open(RUN + "events.json")); frames = [e["frame"] for e in ev if "frame" in e]
m = RealArmModel(arm="right"); m.base = np.array([-252.22, -185.16, 9.45]) / 1000
print("cv2 threads", cv2.getNumThreads())
def t(f, n=5):
    f(); a = []
    for _ in range(n): s = time.perf_counter(); f(); a.append(time.perf_counter() - s)
    return np.median(a)
for fr in frames:
    img = cv2.imread(RUN + fr["file"]); q = m.q(fr["q_raw"])
    fit = lambda: fit_tile_wrist(m, img, q, z=0.014, tile_size_mm=(30.0, 22.0), yaw_deg=90.0)
    reg = lambda: lr.register(m, img, q, np.array([-31.0, -185.0]))
    regp = lambda: lr.register(m, img, q, np.array([-0.4, -65.6]), half_mm=lr.PLACE_HALF_MM)
    td = lambda: m.topdown(img, q, m.tip(q)[:2], 0.014, 100)
    und = lambda: cv2.undistort(img, m.K, m.dist)
    print(f"{fr['file']}: fit_tile_wrist {t(fit)*1000:.0f} ms, register(60) {t(reg)*1000:.0f} ms, register(80) {t(regp)*1000:.0f} ms, topdown {t(td)*1000:.0f} ms of which cv2.undistort {t(und)*1000:.0f} ms, imwrite png {t(lambda: cv2.imencode('.png', img), 3)*1000:.0f} ms, png level1 {t(lambda: cv2.imencode('.png', img, [cv2.IMWRITE_PNG_COMPRESSION, 1]), 3)*1000:.0f} ms")
img = cv2.imread(RUN + frames[0]["file"]); q = m.q(frames[0]["q_raw"])
pr = cProfile.Profile(); pr.enable(); lr.register(m, img, q, np.array([-31.0, -185.0])); pr.disable()
s = io.StringIO(); pstats.Stats(pr, stream=s).sort_stats("tottime").print_stats(6); print(s.getvalue()[-1800:])
