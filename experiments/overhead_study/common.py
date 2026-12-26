import sys, glob, os, json, numpy as np, cv2
import cv2 as _c; _c.setNumThreads(4)
sys.path[:0]=["scripts","src","."]
from scripts.pickup_check import PickupCheck
from scripts import layout_register as lr
from scripts.layout_target import WALL
from scipy.optimize import least_squares
O="/mnt/hdd/mahjongbot/calib_logs/overhead/"; R="/mnt/hdd/mahjongbot/grasp_runs/"
c=PickupCheck("outputs/lack_d435i/table_20261214_170338_034161/marker_pose.json","outputs/integration/d435i_factory_20261214.json")
K=c.s.K; rv0=cv2.Rodrigues(c.s.R)[0].ravel(); t0=c.s.t.copy()
def proj(p,x=None):
    x=np.zeros(6) if x is None else x
    return cv2.projectPoints(np.asarray(p,float),rv0+x[:3],t0+x[3:6],K,None)[0].reshape(-1,2)
