#!/bin/bash
set -euo pipefail
cd "$(dirname "$0")/.."
export PYTHONPATH="$PWD/src:$PWD"
export MUJOCO_GL=egl
if [[ -n "${CUDA_VISIBLE_DEVICES:-}" ]]; then
  export MUJOCO_EGL_DEVICE_ID="${CUDA_VISIBLE_DEVICES%%,*}"
else
  # No GPU assigned. On a desktop, use MuJoCo's default renderer through the display.
  # Headless without a GPU, use CPU rendering (needs: sudo apt install libosmesa6).
  if [[ -n "${DISPLAY:-}" ]]; then unset MUJOCO_GL; else export MUJOCO_GL=osmesa PYOPENGL_PLATFORM=osmesa; fi
  unset MUJOCO_EGL_DEVICE_ID
fi
.venv/bin/python - <<'PY'
import numpy as np, mujoco,cv2,json
from xlerobot_mahjong.scene import Scene
from xlerobot_mahjong.robot import ArmController
s=Scene(arms=1); a=ArmController(s)
for q in [[0,0,0,0,0,1.2],[0,-.6,.8,.9,0,1.2],[0,.6,-.8,-.9,0,1.2]]:
 print('FK',q,a.forward(q))
q=[0,-.6,.8,.9,0,1.2]
a.move_joints(q,2)
print('ACTUAL',a.get_joint_positions(),a.get_end_effector_pose())
print('CONTACTS',[(mujoco.mj_id2name(s.model,mujoco.mjtObj.mjOBJ_GEOM,c.geom1),mujoco.mj_id2name(s.model,mujoco.mjtObj.mjOBJ_GEOM,c.geom2),c.dist) for c in s.data.contact])
cv2.imwrite('outputs/single_arm.png',cv2.cvtColor(s.rgb('front'),cv2.COLOR_RGB2BGR));s.close()
PY
