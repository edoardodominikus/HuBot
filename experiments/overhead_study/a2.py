from common import *
ar=cv2.aruco.ArucoDetector(cv2.aruco.getPredefinedDictionary(cv2.aruco.DICT_4X4_50),cv2.aruco.DetectorParameters())
P_=cv2.aruco.DetectorParameters(); P_.cornerRefinementMethod=cv2.aruco.CORNER_REFINE_SUBPIX
ar2=cv2.aruco.ArucoDetector(cv2.aruco.getPredefinedDictionary(cv2.aruco.DICT_4X4_50),P_)
X=np.array([[48,48,0],[48,-48,0],[-48,-48,0],[-48,48,0]],float)
for f in sorted(glob.glob("outputs/lack_d435i/table_2026*/rgb.png"))+[R+"20261214-230617-dry/start_overhead.png",R+"20261216-141520-grasp/start_overhead.png"]:
    im=cv2.imread(f); 
    for a in (ar,ar2):
        k,i,_=a.detectMarkers(im); print(f[-50:], None if i is None else (k[0].reshape(4,2)-proj(X)).round(2).tolist())
