from common import *
V=[cv2.resize(cv2.imread(f),(850,478),interpolation=cv2.INTER_AREA) for f in sys.argv[2:]]
for v,f in zip(V,sys.argv[2:]): cv2.putText(v,f[-60:],(4,14),0,.45,(0,0,255),1)
V+= [V[0]*0]*(len(V)%2); cv2.imwrite(sys.argv[1],np.vstack([np.hstack(V[i:i+2]) for i in range(0,len(V),2)]))
