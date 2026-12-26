import sys, re
s=open("/mnt/hdd/mahjongbot/calib_logs/wrist_height.py").read(); s=s[:s.index("for n,p,q_,arm,tg in cases:")]
exec(s); T={"W02":1,"W04":1,"W08":1,"W05":2,"W07":2,"W09":2}; ok=bad=un=0
for n,p,q_,arm,tg in cases:
    m=M[arm]; I=cv2.imread(str(p)); q=m.q(q_); r={}
    for k in (T if arm=="right" else [f"W{i}" for i in range(34,41)]):
        try: a,i=lr.stack_layers(m,I,q,WALL[k][0],(-1.9,3.0) if arm=="right" else (0,0))
        except ValueError: continue
        r[k]=(a,i.get("length_mm"))
        if arm=="right": ok+=a==T[k]; bad+=a is not None and a!=T[k]; un+=a is None
    print(n[4:15],arm,r)
print("right: correct",ok,"wrong",bad,"unsure",un)
