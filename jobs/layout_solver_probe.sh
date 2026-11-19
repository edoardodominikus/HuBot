#!/bin/bash
set -euo pipefail
cd "$(dirname "$0")/.."
export PYTHONPATH="$PWD/src:$PWD"
.venv/bin/python - <<'PY'
import numpy as np,mujoco
from xlerobot_mahjong.scene import Scene
from xlerobot_mahjong.layouts import table_config
for step,iterations in [(.002,100),(.001,100),(.002,500)]:
 cfg=table_config('riichi','playing');cfg['timestep']=step;s=Scene(cfg);s.model.opt.iterations=iterations
 initial=np.array([s.tile_pose(i) for i in range(cfg['count'])]);print('initial quat discrepancy',max(np.linalg.norm(initial[i,3:]-cfg['tile_poses'][i][3:]) for i in range(cfg['count'])))
 s.step(3)
 final=np.array([s.tile_pose(i) for i in range(cfg['count'])]);delta=np.linalg.norm(final[:,:3]-initial[:,:3],axis=1);i=np.argmax(delta)
 print(step,iterations,'max delta',delta.max(),'vel',abs(s.data.qvel).max(),'initial',initial[i],'final',final[i], 'geomsize',s.model.geom('tile_'+str(i)+'_collision').size)
 print('warning',s.data.warning.number)
PY
