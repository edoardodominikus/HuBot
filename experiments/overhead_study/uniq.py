from common import *
# cluster frames by wall crop difference
fs=sorted(glob.glob(R+"2026121[4-6]*/*_overhead.png"),key=os.path.getmtime); prev={}
for wall,(x,y,w,h) in dict(R=(860,160,180,240),L=(330,110,130,290)).items():
    reps=[]
    for f in fs:
        a=cv2.GaussianBlur(cv2.imread(f)[y:y+h,x:x+w],(5,5),0).astype(int)
        for r in reps:
            if (abs(a-r[1]).max(2)>45).mean()<.012: r[2].append(f); break
        else: reps.append([f,a,[f]])
    print(wall,len(reps)); 
    json.dump([[r[0],r[2]] for r in reps],open(O+"uniq_%s.json"%wall,"w"))
    for i,r in enumerate(reps): print(i,r[0][len(R):],len(r[2]))
