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
exec timeout --kill-after=3 20 .venv/bin/python -u - <<'PY'
import threading,time,json
from PIL import ImageGrab
from xlerobot_mahjong.scene import Scene
from xlerobot_mahjong.viewer import preview
s=Scene();s.step(1)
state={}
def capture():
 time.sleep(2)
 try:
  ImageGrab.grab(xdisplay=':0').save('outputs/interactive_preview_desktop.png')
  state['desktop_capture']=True
 except Exception as exc:state['capture_error']=str(exc)
t=threading.Thread(target=capture);t.start()
preview(s,4);t.join();s.close()
state['viewer_clean_exit']=True
print(json.dumps(state),flush=True)
open('outputs/interactive_preview.json','w').write(json.dumps(state,indent=2))
PY
