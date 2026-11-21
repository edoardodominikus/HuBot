#!/bin/bash
set -euo pipefail
cd "$(dirname "$0")/.."
export PYTHONPATH="$PWD/src:$PWD"
.venv/bin/python - <<'PY'
import numpy as np,mujoco
from xlerobot_mahjong.scene import Scene
from xlerobot_mahjong.robot import ArmController
s=Scene(arms=1); a=ArmController(s)
R=np.array([[0,0,1],[0,1,0],[-1,0,0.]])
for x in [-.08,-.04,0,.04]:
 for z in [.012,.08,.13]:
  try:
   q=a.inverse([x,-.14,z],R,tolerance=.003)
   print('IK',x,z,q,'err',np.linalg.norm(a.forward(q)[0]-[x,-.14,z]))
  except ValueError as e:print(e)
q=a.inverse([-.04,-.14,.012],R,tolerance=.003)
for g in [-.15,0,.2,.4,1.2]:
 q[-1]=g; a.forward(q)
 print('GRIPPER',g)
 for name in ['fixed_jaw_box4','fixed_jaw_box5','moving_jaw_box2','moving_jaw_box3']:
  geom=a.model.geom('left_'+name)
  print(name,a.scratch.geom_xpos[geom.id])
PY
