"""Per move: profile and settle split from a motor server log (10 Hz samples). Read only."""
import json, sys, numpy as np
J = ["shoulder_pan", "shoulder_lift", "elbow_flex", "wrist_flex", "wrist_roll"]
LIM = np.array([80, 100, 110, 80, 80])
def moves(f):
    d = json.load(open(f)); S = d["samples"]; C = d["commands"]; out = []
    T = np.array([s["t"] for s in S]); G = np.array([[s["goal"].get(j, s["pos"][j]) for j in J] for s in S], float)
    P = np.array([[s["pos"][j] for j in J] for s in S], float)
    for i, c in enumerate(C):
        m = c["msg"]
        if m["cmd"] != "move": continue
        t0 = c["t"]; t1 = C[i + 1]["t"] if i + 1 < len(C) else T[-1]
        k = np.where((T > t0) & (T <= t1 + .005))[0]
        if len(k) < 3: continue
        g = np.array([m["goal"][j] for j in J], float)
        prev = G[k[0] - 1] if k[0] else P[0]; before = P[k[0] - 1] if k[0] else P[0]
        e = np.where((np.abs(G[k] - g) < .5).all(1))[0]
        done = len(e) > 0; n = e[0] + 1 if done else len(k)
        kp = k[:n]; ks = k[n:]
        t = np.r_[t0, T[kp]]; gg = np.vstack([prev, G[kp]]); pp = np.vstack([before, P[kp]])
        w = 3 if len(t) > 6 else 2
        vg = (np.abs(gg[w:] - gg[:-w]) / (t[w:] - t[:-w])[:, None]).max(0) if len(t) > w else np.zeros(5)
        vp = (np.abs(pp[w:] - pp[:-w]) / (t[w:] - t[:-w])[:, None]).max(0) if len(t) > w else np.zeros(5)
        lag = np.abs(P[kp] - G[kp]).max(0)
        Gs = np.vstack([G[kp[-1]], G[ks]]) if len(ks) else G[kp[-1]][None]
        ncorr = int((np.abs(np.diff(Gs, axis=0)).max(1) > 0).sum())
        con = None
        if m.get("contact"):
            L = (P[kp] - G[kp])[:, 1:4]
            if len(L) > 10: con = np.abs(L[10:] - L[9]).max(0).astype(int).tolist()
        out.append(dict(id=m["id"], t0=t0, dur=t1 - t0, speed=m.get("speed") or 100, settle=m.get("settle") is not False,
            contact=con if m.get("contact") else None, isc=bool(m.get("contact")), dist=np.abs(g - prev).max(), joint=J[int(np.abs(g - prev).argmax())],
            prof=T[kp[-1]] - t0, rest=t1 - T[kp[-1]], ncorr=ncorr, vg=vg.round().astype(int).tolist(), vp=vp.round().astype(int).tolist(),
            lag=lag.astype(int).tolist(), end_err=(P[kp[-1]] - g).astype(int).tolist(), final=(P[k[-1]] - g).astype(int).tolist(),
            frac=round(float((lag / LIM).max()), 2), done=done, goal=g.tolist(), prev=prev.tolist()))
    return out
if __name__ == "__main__":
    for f in sys.argv[1:]:
        print(f.split("/")[-1])
        for r in moves(f):
            print(f"{r['id']:3d} t{r['t0']:6.1f} dur{r['dur']:5.1f} v{r['speed']:4.0f} {'S' if r['settle'] else '-'}{'C' if r['isc'] else '-'} d{r['dist']:4.0f} {r['joint'][:9]:9s} prof{r['prof']:5.2f} rest{r['rest']:5.2f} n{r['ncorr']} vg{r['vg']} vp{r['vp']} lag{r['lag']} ({r['frac']}) end{r['end_err']} fin{r['final']} contact{r['contact']}")
