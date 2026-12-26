import sys,cv2,numpy as np
S=sys.argv[1]; D="outputs/integration/combined_1713/frames/803904032916703/"
a=cv2.imread(D+"rgb.png")
b=cv2.resize(a[140:480,780:960],None,fx=4,fy=4,interpolation=cv2.INTER_CUBIC)
for i in range(0,180,20): cv2.putText(b,str(780+i),(i*4,12),0,.45,(0,0,255),1); cv2.line(b,(i*4,0),(i*4,1360),(0,0,255),1)
for j in range(0,340,20): cv2.putText(b,str(140+j),(0,j*4+12),0,.45,(255,0,0),1); cv2.line(b,(0,j*4),(720,j*4),(255,0,0),1)
c=cv2.resize(a[170:260,440:560],None,fx=6,fy=6,interpolation=cv2.INTER_CUBIC)
for i in range(0,120,20): cv2.putText(c,str(440+i),(i*6,12),0,.45,(0,0,255),1); cv2.line(c,(i*6,0),(i*6,540),(0,0,255),1)
for j in range(0,90,10): cv2.putText(c,str(170+j),(0,j*6+12),0,.45,(255,0,0),1); cv2.line(c,(0,j*6),(720,j*6),(255,0,0),1)
cv2.imwrite(S+"/crop.png",np.vstack([c,b]))
