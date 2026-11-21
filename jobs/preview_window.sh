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
export QT_QPA_FONTDIR=/usr/share/fonts/truetype/dejavu
exec timeout --kill-after=3 15 .venv/bin/python -u - <<'PY'
import threading,time,subprocess,re,json
from xlerobot_mahjong.scene import Scene
from xlerobot_mahjong.viewer import preview
s=Scene();s.step(1);state={}
def capture():
 time.sleep(2)
 p=subprocess.run(['xwininfo','-root','-tree'],capture_output=True,text=True)
 names=[line.strip() for line in p.stdout.splitlines() if 'Mahjong RGB preview' in line]
 state['window_found']=bool(names);state['window_description']=names
 if names:
  wid=names[0].split()[0]
  subprocess.run(['xwd','-silent','-id',wid,'-out','outputs/preview_window.xwd'],check=True,timeout=3)
t=threading.Thread(target=capture);t.start();preview(s,5);t.join();s.close()
state['clean_exit']=True
open('outputs/preview_window.json','w').write(json.dumps(state,indent=2));print(state)
PY
