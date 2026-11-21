#!/usr/bin/env bash
# No motor port is opened. No motor commands are sent.
set -u
root=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)
lsb_release -a
uname -a
id
lsusb || true
lsusb -t || true
ls -l /dev/serial/by-id/ /dev/v4l/by-path/ /dev/ttyACM* /dev/ttyUSB* /dev/video* 2>/dev/null || true
nvidia-smi || true
shopt -s nullglob
all_devices=(/dev/ttyACM* /dev/ttyUSB* /dev/video*)
if ((${#all_devices[@]})); then
    getfacl "${all_devices[@]}" 2>/dev/null || true
    fuser -v "${all_devices[@]}" 2>/dev/null || true
fi
if [[ -x "$root/scripts/v4l2_inspect" ]]; then
    shopt -s nullglob
    devices=(/dev/video*)
    if ((${#devices[@]})); then "$root/scripts/v4l2_inspect" "${devices[@]}"; fi
fi
