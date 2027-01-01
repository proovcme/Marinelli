"""Paired speaker similarity on the same adjacent lines, excluding other roles."""

from pathlib import Path
import numpy as np
import sys, json

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "studio"))
from voice_match import p, features, sf

out = p / "lora100"
rows = json.loads((p / "lines.json").read_text())
cache = out / "checks"
cache.mkdir(exist_ok=True)


def vector(root, r):
    f = root / "parts/short" / (r["id"] + ".wav")
    dst = cache / (root.name + "-" + f.stem + ".npy")
    if not dst.exists() or dst.stat().st_mtime < f.stat().st_mtime:
        np.save(dst, features(*sf.read(f))[0])
    return np.load(dst)


pairs = []
for a, b in zip(rows, rows[1:]):
    if a["voice"] != b["voice"] or b["voice"] != "short" or b["start"] - a["end"] > 2:
        continue
    if not all((out / "metadata" / (x["id"] + ".json")).exists() for x in (a, b)):
        continue
    values = [float(vector(root, a) @ vector(root, b)) for root in [p / "studio", out]]
    pairs.append([a["id"], b["id"], *values])
if pairs:
    m = np.asarray([r[2:] for r in pairs])
    print(len(m), "adjacent pairs, V2 then LoRA. mean, median, p10, improved")
    print(
        m.mean(axis=0),
        np.median(m, axis=0),
        np.percentile(m, 10, axis=0),
        sum(m[:, 1] > m[:, 0]),
    )
    (cache / "pairs.json").write_text(json.dumps(pairs, indent=2))
