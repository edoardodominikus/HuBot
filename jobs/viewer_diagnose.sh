#!/bin/bash
set -euo pipefail
cd "$(dirname "$0")/.."
export PYTHONPATH="$PWD/src:$PWD"
export MUJOCO_GL=glfw
exec timeout --kill-after=3 15 .venv/bin/python -u - <<'PY'
import faulthandler
faulthandler.dump_traceback_later(6,repeat=True)
print('before import')
import glfw
print('before glfw init')
print('init',glfw.init())
print('before window')
w=glfw.create_window(320,240,'Mahjong viewer diagnostic',None,None)
print('window',w)
if w:
 glfw.make_context_current(w)
 glfw.swap_buffers(w)
 glfw.poll_events()
 glfw.destroy_window(w)
glfw.terminate()
print('clean exit')
PY
