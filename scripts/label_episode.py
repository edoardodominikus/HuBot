"""Label recorded episodes after the run (when the y/n question at the end was not answered).

    python scripts/label_episode.py                       # list episodes and their labels
    python scripts/label_episode.py 20261125-210806 yes   # the tile stood
    python scripts/label_episode.py 20261125-210806 no    # it did not
    python scripts/label_episode.py 20261201-101500-grasp/003_flip no   # one episode of a --loop run

The run folder may be given by any unique part of its name. Only episodes whose run completed can be
labelled "yes" (a stopped run is always a failure).
"""
import json
import sys
from datetime import datetime
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from grasp_tile import runs_dir  # noqa: E402


def episodes():
    return sorted(list(runs_dir().glob("*/episode/episode.json")) + list(runs_dir().glob("*/episodes/*/episode.json")))


def name(p):
    """20261125-210806-grasp, or 20261201-101500-grasp/003_flip for one of several episodes in a run (--loop)."""
    d = p.parent
    return d.parent.name if d.name == "episode" else f"{d.parent.parent.name}/{d.name}"


def main(argv):
    eps = episodes()
    if not argv:
        for p in eps:
            m = json.loads(p.read_text())
            print(f"{name(p)}: success={m.get('success')} ({m.get('label_source', 'operator')}) outcome={m.get('outcome')}")
        return 0
    if len(argv) != 2 or argv[1] not in ("yes", "no"):
        print(__doc__)
        return 2
    hits = [p for p in eps if argv[0] in name(p)]
    if len(hits) != 1:
        print(f"{len(hits)} episodes match {argv[0]!r}: {[name(p) for p in hits]}")
        return 1
    p = hits[0]
    m = json.loads(p.read_text())
    if argv[1] == "yes" and m.get("outcome") != "completed":
        print(f"refused: the run did not complete ({m.get('outcome')})")
        return 1
    m["success"] = argv[1] == "yes"
    m["label_source"] = f"label_episode.py {datetime.now().isoformat(timespec='seconds')}"
    p.write_text(json.dumps(m, indent=1) + "\n")
    print(f"{name(p)}: success={m['success']}")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
