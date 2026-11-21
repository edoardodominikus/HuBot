#!/bin/bash
set -euo pipefail
cd "$(dirname "$0")/.."
export PYTHONPATH="$PWD/src:$PWD"
.venv/bin/python - <<'PY'
import numpy as np
from xlerobot_mahjong.scene import Scene
from xlerobot_mahjong.layouts import table_config
for variant in ['taiwanese','riichi']:
 for stage in ['walls','dealt','playing']:
  cfg=table_config(variant,stage);s=Scene(cfg);ps=cfg['table_fixture']['placements'];initial=np.array([p['pose'][:3] for p in ps]);s.step(2)
  poses=np.array([s.tile_pose(i) for i in range(cfg['count'])]);delta=np.linalg.norm(poses[:,:3]-initial,axis=1)
  print(variant,stage,'max delta',delta.max(),'max velocity',abs(s.data.qvel).max(),'worst',[(ps[i]['zone'],ps[i]['seat'],round(delta[i],5),poses[i].tolist()) for i in np.argsort(delta)[-3:]])
PY
