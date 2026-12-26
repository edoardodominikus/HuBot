#!/bin/bash
# Detector environment (.venv-yolo). Add --perception for the optional MoGe-2 and SAM 3 code (not the weights).
set -euo pipefail
cd "$(dirname "$0")/.."
VENV="${MAHJONG_YOLO_VENV:-.venv-yolo}"
MODELS="${MAHJONG_MODELS:-models}"
unset PYTHONPATH
/usr/bin/python3.12 -m venv "$VENV"
"$VENV/bin/python" -m pip install --index-url https://download.pytorch.org/whl/cu128 torch==2.8.0 torchvision==0.23.0
"$VENV/bin/python" -m pip install -r requirements-yolo.txt
if [[ "${1:-}" == "--perception" ]]; then
  "$VENV/bin/python" -m pip install -r requirements-perception.txt
  # Exact upstream versions that were used on the real table.
  work=$(mktemp -d); trap 'rm -rf "$work"' EXIT
  mkdir -p "$MODELS/moge/pkg" "$MODELS/sam"
  git clone -q https://github.com/microsoft/MoGe.git "$work/moge"
  git -C "$work/moge" archive 74fbce054ebed49800de42d0ad0e83495065719a moge LICENSE | tar -x -C "$MODELS/moge/pkg"
  git clone -q https://github.com/EasternJournalist/utils3d-moge.git "$work/utils3d"
  git -C "$work/utils3d" archive 62f09d58509485564e24d5d9f6aac9ee9ebc0c37 utils3d_moge | tar -x -C "$MODELS/moge/pkg"
  echo "Now add the two weight files, see docs/reproduce.md, section Optional models."
fi
echo "Ready. Python: $VENV/bin/python"
