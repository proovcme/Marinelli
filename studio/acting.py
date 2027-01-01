from performance import playline
from voice_match import *
from scipy.ndimage import gaussian_filter1d
from scipy.signal import find_peaks
import pyworld as world

R = 24000


def analyse(x):
    x = np.ascontiguousarray(x, dtype="float64")
    f, t = world.dio(x, R, f0_floor=70.0, f0_ceil=360.0, frame_period=10.0)
    f = world.stonemask(x, f, t, R)
    mask = f > 0
    if mask.sum() < 9:
        return None
    ap = world.d4c(x, f, t, R)
    return np.median(ap[mask, 10:300:24], axis=0)


def measure(x):
    n = len(x) // 240
    rms = np.sqrt((x[: 240 * n].reshape(-1, 240) ** 2).mean(axis=1))
    env = gaussian_filter1d(rms, 2)
    active = np.flatnonzero(env > max(0.0015, np.percentile(env, 95) * 0.11))
    if len(active) < 7:
        raise ValueError("silent")
    i = max(0, active[0] - 6)
    j = min(n, active[-1] + 9)
    breaks = np.split(active, np.flatnonzero(np.diff(active) > 16) + 1)
    gaps = [
        ((a[-1] + b[0]) * 0.005, (b[0] - a[-1]) * 0.01)
        for a, b in zip(breaks, breaks[1:])
        if (a[-1] - i) > 22 and (j - b[0]) > 22
    ]
    return float(i * 0.01), float(j * 0.01), gaps, env


def blocks(x, original, match):
    # Time is always relative to this cue. Do not cut Russian consonants to force a pause.
    a, b, g, env = measure(x)
    try:
        c, d, h, _ = measure(original)
    except ValueError:
        c, d, h = 0, len(original) / R, []
    dur = len(original) / R
    start = min(c, 0.48, max(0, dur - (b - a) * 0.84))
    length = min(dur - start, max((b - a) * 0.84, min(d - start, (b - a) * 1.23)))
    end = start + length
    anchors = [(a, start), (b, end)]
    if match:
        for t, gap in sorted(h, key=lambda e: -e[1])[:2]:
            if not start + 0.34 < t < end - 0.34:
                continue
            want = a + (b - a) * (t - start) / length
            nearby = [
                (abs(u - want), u, w) for u, w in g if abs(u - want) < 0.19 * (b - a)
            ]
            if not nearby:
                continue
            _, u, w = min(nearby)
            cand = sorted(
                anchors
                + [
                    (u - min(0.16, w * 0.29), t - min(gap * 0.33, 0.22)),
                    (u + min(0.16, w * 0.29), t + min(gap * 0.33, 0.22)),
                ]
            )
            pieces = list(zip(cand[::2], cand[1::2]))
            if all(
                y - i > 0.26 and 0.78 < (z - j) / (y - i) < 1.32
                for (i, j), (y, z) in pieces
            ):
                anchors = cand
    return [
        (float(i), float(y), float(j), float(z))
        for (i, j), (y, z) in zip(anchors[::2], anchors[1::2])
    ]


def process(x, orig, reliable):
    plan = blocks(x, orig, reliable)
    a, b, c, d = plan[0]
    if b - a > 0.35 and (d - c) / (b - a) > 0.74 and reliable:
        y = playline(x, orig, plan)
        if np.isfinite(y).all() and np.std(y) > 0.002 and max(abs(y)) < 2.5:
            return y, plan, "praat"
    # For short or noisy cues the renderer handles time compression.
    return x, plan, "dry"


def evaluate(w, a, role_vec, ap, seconds, text):
    aa = features(w, R)
    st = compare(a, aa)
    va = analyse(w) if ap is not None else None
    diff = float(np.abs(va - ap).mean()) if va is not None else 0.25
    b, e, g, env = measure(w)
    rel = (e - b) / seconds
    peaks = find_peaks(env, distance=9, prominence=0.11 * env.max())[0]
    vowels = sum(c in "аеёиоуыэюя" for c in text.lower())
    missing = abs(len(peaks) - vowels) / max(3, vowels)
    sim = float(aa[0] @ role_vec)
    st.update(
        ap_delta=round(diff, 4),
        bank=round(sim, 3),
        length=round(e - b, 3),
        syllable_delta=round(missing, 3),
    )
    st["rank"] = round(
        0.75 * st["score"]
        + 0.25 * sim
        - 0.12 * diff
        - 0.28 * max(0, rel - 1.10)
        - 0.23 * max(0, 0.66 - rel)
        - 0.15 * missing,
        5,
    )
    return st
