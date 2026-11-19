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
import json,platform,subprocess,os
import mujoco,numpy,cv2,scipy,yaml
from OpenGL import GL
from xlerobot_mahjong.scene import Scene
s=Scene();s.rgb()
r={'platform':platform.platform(),'python':platform.python_version(),'mujoco':mujoco.__version__,'numpy':numpy.__version__,'opencv':cv2.__version__,'scipy':scipy.__version__,'gl_vendor':GL.glGetString(GL.GL_VENDOR).decode(),'gl_renderer':GL.glGetString(GL.GL_RENDERER).decode(),'gl_version':GL.glGetString(GL.GL_VERSION).decode(),'allocated_physical_gpu':os.environ.get('CUDA_VISIBLE_DEVICES'),'egl_device':os.environ.get('MUJOCO_EGL_DEVICE_ID')}
for name,cmd in {'uname':['uname','-a'],'os':['lsb_release','-a'],'gpu':['nvidia-smi'],'ram':['free','-h'],'storage':['df','-h','.'],'cpu':['lscpu']}.items():r[name]=subprocess.run(cmd,capture_output=True,text=True).stdout
open('outputs/environment.json','w').write(json.dumps(r,indent=2));print(json.dumps({k:v for k,v in r.items() if k not in ['gpu','cpu','storage','ram']},indent=2));s.close()
PY
