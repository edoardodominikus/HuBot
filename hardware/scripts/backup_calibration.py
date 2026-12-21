"""Copy existing calibration files to a new timestamped directory with hashes."""
import hashlib
import json
import shutil
from datetime import datetime, timezone
from pathlib import Path

from common import ROOT


def backup():
    from lerobot.utils.constants import HF_LEROBOT_CALIBRATION
    roots = [Path(HF_LEROBOT_CALIBRATION), ROOT / "configs/calibration"]
    dest = ROOT / "calibration_backups" / datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S_%fZ")
    dest.mkdir(parents=True, exist_ok=False)
    manifest = []
    for index, root in enumerate(roots):
        if not root.exists():
            continue
        for path in sorted(root.rglob("*.json")):
            target = dest / str(index) / path.relative_to(root)
            target.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(path, target)
            manifest.append({"source": str(path), "backup": str(target), "sha256": hashlib.sha256(target.read_bytes()).hexdigest()})
    # Preserve existing device offsets and limits read without modifying the bus.
    inventory = ROOT / "diagnostics/motors.json"
    if inventory.exists():
        target = dest / "motor-inventory.json"
        shutil.copy2(inventory, target)
        manifest.append({"source": str(inventory), "backup": str(target), "sha256": hashlib.sha256(target.read_bytes()).hexdigest()})
    (dest / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    print(f"Backup: {dest} ({len(manifest)} files)")
    return dest

if __name__ == "__main__":
    backup()
