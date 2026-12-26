#!/usr/bin/env bash
set -euo pipefail
root=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)
cd "$root"
if [[ ! -x .venv/bin/python ]]; then /usr/bin/python3.12 -m venv .venv; fi
source scripts/env.sh
python -m pip install 'pip==26.3'
python -m pip install --index-url https://download.pytorch.org/whl/cu128 'torch==2.10.0' 'torchvision==0.25.0'
python -m pip install --no-deps --index-url https://download.pytorch.org/whl/cpu 'torchcodec==0.10.0'
python -m pip install -r requirements.txt
python -m pip check
# requirements-installed.txt in git is the list from the machine that ran the demo: do not overwrite it.
mkdir -p logs
python -m pip freeze > logs/requirements-installed.txt
cc -Wall -Wextra -Werror -O2 scripts/v4l2_inspect.c -o scripts/v4l2_inspect
echo 'Installation finished. No motors were opened and no GPU workloads were started.'
