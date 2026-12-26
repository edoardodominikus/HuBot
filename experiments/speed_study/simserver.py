"""Offline stand-in for arm_server.py: the real Arm.move / settle code (copied files) on a virtual clock with a
friction and gravity servo model fitted to the 2026-12-16 logs. No serial port, no motors.
    python simserver.py LOG   replays the commands of a motor log and compares the time of every move."""
import json, math, sys, os
sys.dont_write_bytecode = True
HERE = os.path.dirname(os.path.abspath(__file__))
SRC = os.environ.get("SERVER_COPY", HERE + "/server_copy"); sys.path.insert(0, SRC)
import move_pose as mp
assert os.path.dirname(os.path.abspath(mp.__file__)) == os.path.abspath(SRC)
ARM = mp.ARM
PROFILE = json.load(open("/mnt/linux-data/edoardo/Projects/S0101-ARM/so101_workspace/configs/right/motion.json"))
# resting error band (pos - goal, counts): a joint stays put while its error is inside the band
BAND = {"shoulder_pan": (-12, 12), "shoulder_lift": (2, 38), "elbow_flex": (1, 38), "wrist_flex": (-4, 8), "wrist_roll": (-1, 1)}
TAU = 0.22          # s, approach to the band edge
READ = 0.0034       # s per position read and write round, from the 0.1034 s tick


class Clock:
    t = 0.0
    def now(self): return self.t
    def sleep(self, s): self.t += s


class SimArm(mp.Arm):
    def __init__(self, pos, profile, clk):
        self.clk, self.p, self.last = clk, {j: float(pos[j]) for j in ARM}, clk.t
        super().__init__(None, profile, profile["multi_joint"], {j: tuple(profile["validated_ranges_raw"][j]) for j in ARM},
                         clock=clk.now, sleep=clk.sleep)
        self.goal = {j: int(pos[j]) for j in ARM}; self.holding = True; self.peak_lag = {j: 0 for j in ARM}
        s = profile["multi_joint"]["servo_speed_raw"]; self.vcap = 0.8 * s   # 150 gave 115 to 120 at most (11-25)
        self.tau = TAU if profile["acceleration_raw"] == 1 else 0.17
    def evolve(self):
        dt = self.clk.t - self.last; self.last = self.clk.t
        n = max(1, int(math.ceil(dt / 0.01)))
        for _ in range(n):
            h = dt / n
            for j in ARM:
                lo, hi = BAND[j]; g = self.goal[j]; x = self.p[j]
                eq = min(max(x, g + lo), g + hi); d = (eq - x) * (1 - math.exp(-h / self.tau))
                self.p[j] = x + max(-self.vcap * h, min(self.vcap * h, d))
    def positions(self):
        self.clk.t += READ; self.evolve(); pos = {j: int(round(self.p[j])) for j in ARM}
        self.samples.append({"t": self.clk.t, "goal": dict(self.goal), "pos": pos}); return pos
    def command(self, goals):
        self.evolve()
        for j in ARM:
            lo, hi = self.ranges[j]
            if not lo <= goals[j] <= hi: raise mp.Stop(f"{j} goal {goals[j]} outside reviewed range [{lo}, {hi}]")
        self.goal = {j: int(goals[j]) for j in ARM}


class Never:
    def pressed(self): return False


def gripper_seconds(dist, speed, stalls=False):
    return 0.45 + dist / speed + (0.55 if stalls else 0.0)   # 374: 4.2, 279: 3.3, 270 with a stall: 3.7 s measured


if __name__ == "__main__":
    from moves import moves
    sys.stdout.flush()
    tot = [0, 0]
    d = json.load(open(sys.argv[1])); C = d["commands"]; S = d["samples"]; M = {r["id"]: r for r in moves(sys.argv[1])}
    clk = Clock(); arm = None; real_print = print
    import builtins
    for c in C:
        m = c["msg"]
        if m["cmd"] != "move" or m["id"] not in M: continue
        if arm is None: arm = SimArm(S[0]["pos"], PROFILE, clk)
        t = clk.t; builtins.print = lambda *a, **k: None
        try: arm.move({j: int(m["goal"][j]) for j in ARM}, Never(), speed=m.get("speed"), contact=m.get("contact"), settle=m.get("settle", True)); why = ""
        except mp.Stop as e: why = str(e)
        builtins.print = real_print
        r = M[m["id"]]; sim = clk.t - t; tot[0] += r["dur"]; tot[1] += sim
        print(f"{m['id']:3d} real {r['dur']:5.1f} model {sim:5.1f} {sim - r['dur']:+5.1f} {why}")
    print("sum of moves: real %.1f s, model %.1f s (%+.1f%%)" % (tot[0], tot[1], 100 * (tot[1] / tot[0] - 1)))
