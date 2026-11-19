import cv2
import numpy as np

cap = cv2.VideoCapture("outputs/dual_arm_sort.mp4")
frames = []
for t in [9, 11, 13, 14, 15, 16, 17, 18]:
    cap.set(cv2.CAP_PROP_POS_MSEC, t * 1000)
    ok, im = cap.read()
    if ok:
        cv2.putText(im, str(t), (10, 30), 0, 1, (0, 0, 255), 2)
        frames.append(im)
cv2.imwrite(
    "outputs/dual_debug.jpg", np.vstack([np.hstack(frames[i : i + 4]) for i in [0, 4]])
)
cap.release()
