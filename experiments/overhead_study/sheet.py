"""contact sheet of wall crops: sheet.py out wall files..."""
from common import *
wall=sys.argv[2]; V=[]
box=(860,160,180,240) if wall=="R" else (330,110,130,290)
for f in sys.argv[3:]:
    im=cv2.imread(f); x,y,w,h=box; a=cv2.resize(im[y:y+h,x:x+w],None,fx=3.2,fy=3.2,interpolation=cv2.INTER_CUBIC); cv2.putText(a,"/".join(f.split("/")[-2:])[4:36],(4,14),0,.45,(0,0,255),1); V.append(a)
cv2.imwrite(sys.argv[1],np.vstack([np.hstack((V[i:i+3]+[V[0]*0]*3)[:3]) for i in range(0,len(V),3)]))
