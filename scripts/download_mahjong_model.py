"""Download the selected public checkpoint without deserializing or executing it."""

import hashlib
import json
import urllib.request
import zipfile
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def main():
    repo = "nikmomo/Mahjong-YOLO"
    dest = ROOT / "assets/models/mahjong-yolo11s"
    dest.mkdir(parents=True, exist_ok=True)
    revision = "28ffceed232ad95fd019c47a6c51ae7c78791a0e"
    expected_sha256 = "1b755721c3b581fe550d9568c85a6c5cf12558c6232453943b73dc669eafd6fd"
    remote_path = "trained_models_v2/yolo11s_best.pt"
    url = f"https://raw.githubusercontent.com/{repo}/{revision}/{remote_path}"
    path = dest / "yolo11s_best.pt"
    partial = path.with_suffix(".pt.part")
    with (
        urllib.request.urlopen(url, timeout=60) as response,
        partial.open("wb") as output,
    ):
        while chunk := response.read(1024 * 1024):
            output.write(chunk)
    if partial.stat().st_size < 1_000_000 or not zipfile.is_zipfile(partial):
        raise ValueError("Download is not the expected checkpoint ZIP container")
    digest = hashlib.sha256(partial.read_bytes()).hexdigest()
    if digest != expected_sha256:
        raise ValueError("Checkpoint checksum does not match the pinned source")
    partial.replace(path)
    for name in ["LICENSE", "README.md"]:
        (dest / ("UPSTREAM_" + name)).write_bytes(
            urllib.request.urlopen(
                f"https://raw.githubusercontent.com/{repo}/{revision}/{name}",
                timeout=30,
            ).read()
        )
    manifest = {
        "repository": f"https://github.com/{repo}",
        "revision": revision,
        "upstream_path": remote_path,
        "download_url": url,
        "bytes": path.stat().st_size,
        "sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
        "download_date": datetime.now(timezone.utc).isoformat(),
        "inference_tested": False,
        "note": "Downloaded only, not deserialized or executed. Repository license preserved, dependency and dataset terms are separate.",
    }
    (dest / "manifest.json").write_text(json.dumps(manifest, indent=2))
    print(json.dumps(manifest, indent=2))


if __name__ == "__main__":
    main()
