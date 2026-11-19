#!/bin/bash
set -euo pipefail
cd "$(dirname "$0")/.."
export PYTHONPATH="$PWD/src:$PWD"
export MUJOCO_GL=glfw
exec timeout --kill-after=3 15 .venv/bin/python -u - <<'PY'
import faulthandler
faulthandler.dump_traceback_later(6,repeat=True)
import glfw
print('init',glfw.init(),flush=True)
glfw.window_hint(glfw.CONTEXT_CREATION_API,glfw.EGL_CONTEXT_API)
print('create EGL window',flush=True)
w=glfw.create_window(320,240,'Mahjong EGL viewer diagnostic',None,None)
print('window',bool(w),flush=True)
if w:
 glfw.make_context_current(w);glfw.swap_buffers(w);glfw.poll_events();glfw.destroy_window(w)
glfw.terminate();print('clean exit')
PY
