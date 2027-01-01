"""Conservative pitch offset for adjacent lines. Keep internal pitch motion and timing."""

import json
from pathlib import Path
import numpy as np
import parselmouth as pm
from parselmouth.praat import call
import soundfile as sf
from expression import ref, g


def shifted(x, step):
    snd = pm.Sound(x, sampling_frequency=g.R)
    m = call(snd, "To Manipulation", 0.01, 72, 320)
    tier = call(m, "Extract pitch tier")
    call(tier, "Multiply frequencies", 0.0, snd.xmax, float(2 ** (step / 12)))
    call([tier, m], "Replace pitch tier")
    y = call(m, "Get resynthesis (overlap-add)").values[0].copy()
    y *= min(0.965 / max(abs(y).max(), 1e-8), np.std(x) / max(1e-8, np.std(y)))
    return y


def align(d, rows, out):
    out.mkdir(exist_ok=True, parents=True)
    stats = {}
    values = {}
    for r in rows:
        if r["voice"] != "short" or r.get("uncertain"):
            continue
        i = r["id"]
        f = d / "parts/short" / (i + ".wav")
        if not f.exists():
            continue
        x, s = sf.read(f)
        assert s == g.R
        v, h, *_ = g.features(x, s)
        a, b, _ = ref(r)
        if min(h, b) < 80 or max(h, b) > 270 or len(x) < 0.55 * s or v @ a < 0.2:
            continue
        values[i] = (x, v, h, a, b)
    offsets = {}
    for r, t in zip(rows, rows[1:]):
        i, j = r["id"], t["id"]
        if i not in values or j not in values or t["start"] - r["end"] > 2:
            continue
        _, _, h, _, b = values[i]
        _, _, k, _, c = values[j]
        desired = 12 * np.log2(c / b)
        actual = 12 * np.log2(k / h)
        if 2 <= abs(desired) <= 11 and actual * np.sign(desired) < 0.5 * abs(desired):
            delta = np.clip(0.36 * (desired - actual), -1.6, 1.6)
            offsets.setdefault(i, []).append(-delta)
            offsets.setdefault(j, []).append(delta)
    for i, ls in offsets.items():
        x, v, h, a, b = values[i]
        step = float(np.mean(ls))
        if (
            abs(step) < 0.45
            or abs(12 * np.log2(b / h) - step) > abs(12 * np.log2(b / h)) + 0.5
        ):
            continue
        y = shifted(x, step)
        if len(y) != len(x) or not np.isfinite(y).all():
            continue
        u, k, *_ = g.features(y, g.R)
        if not k or v @ u < 0.955 or u @ a < v @ a - 0.03:
            continue
        change = float(12 * np.log2(k / h))
        if abs(change - step) > 0.55:
            continue
        stats[i] = [step, change, float(v @ u)]
        g.wav(out / (i + ".wav"), y)
    return stats


if __name__ == "__main__":
    d = g.p / "lora100"
    rows = json.loads((g.p / "lines.json").read_text())
    out = d / "register-test"
    stats = align(d, rows, out)
    print(len(stats), list(stats.items())[:4])


def apply_register(d, rows):
    import shutil

    out = d / "register"
    stats = align(d, rows, out)
    for i in stats:
        target = d / "parts/short" / (i + ".wav")
        temp = target.with_suffix(".register.wav")
        shutil.copyfile(out / target.name, temp)
        temp.replace(target)
    (d / "register.json").write_text(json.dumps(stats, indent=2))
