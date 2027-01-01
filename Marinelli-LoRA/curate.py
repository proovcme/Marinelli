"""Omit doubtful ASR fragments in the pilot corpus."""

from pathlib import Path
import json

folder = Path("local")
omit = set(
    """e1-1225.798 e1-1274.491 e1-1277.391 e1-1421.891 e1-1814.224
e2-1713.546 e2-2847.703 e3-180.358 e3-842.358 e4-703.083 e6-1781.636
e6-1797.169 e6-2260.569 e7-1137.395 e7-718.191""".split()
)
rows = [
    r
    for r in json.loads((folder / "candidates.json").read_text())
    if Path(r["file"]).stem not in omit
]
for split in ("train", "val"):
    items = [r for r in rows if r["split"] == split]
    print(split, len(items), round(sum(r["end"] - r["start"] for r in items), 1))
(folder / "selected.json").write_text(json.dumps(rows, ensure_ascii=False, indent=2))
