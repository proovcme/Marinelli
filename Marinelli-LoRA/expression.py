"""Preserve original changes of register and relative emphasis between nearby phrases."""

import numpy as np
from functools import lru_cache
import guided_episode as g


@lru_cache(maxsize=768)
def reference(start, end):
    y = g.original({"start": start, "end": end})
    v, hz, *_ = g.features(y, g.R)
    n = len(y) // 480
    levels = 10 * np.log10(1e-10 + (y[: n * 480].reshape(n, 480) ** 2).mean(axis=1))
    top = float(np.percentile(levels, 85))
    return v, hz, top


def ref(r):
    return reference(r["start"], r["end"])


def transition(a, b):
    # Each tuple carries the synthesized and original voice vector, F0 and energy.
    va, ha, oa, fa, la = a
    vb, hb, ob, fb, lb = b
    sim = float(va @ vb)
    if min(fa, fb, ha, hb) <= 0:
        return 0.17 * sim
    delta = float(np.clip(12 * np.log2(fb / fa), -12, 12))
    actual = float(12 * np.log2(hb / ha))
    change = max(abs(delta) / 6, abs(lb - la) / 10, 1 - float(oa @ ob))
    weight = 0.16 + 0.32 * max(0, 1 - change)
    return weight * sim - 0.032 * min(9, abs(delta - actual))


def mix_levels(rows):
    levels = {}
    for i, r in enumerate(rows):
        if r["voice"] != "short" or r.get("uncertain"):
            continue
        _, hz, db = ref(r)
        nearby = [
            ref(a)[2]
            for a in rows[max(0, i - 5) : i + 6]
            if a["voice"] == "short"
            and abs(a["start"] - r["start"]) < 18
            and not a.get("uncertain")
            and ref(a)[1]
        ]
        if hz and len(nearby) >= 2:
            levels[r["id"]] = round(
                float(np.clip(0.62 * (db - np.median(nearby)), -3.5, 3.5)), 2
            )
    return levels
