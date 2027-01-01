from actor_model import *
from parselmouth.praat import call
from scipy.ndimage import gaussian_filter1d
from scipy.signal import find_peaks

folder2 = folder / "performance-v1"


def describe(x):
    s = pm.Sound(x, sampling_frequency=24000)
    pt = s.to_pitch(time_step=0.01, pitch_floor=72, pitch_ceiling=320)
    f = pt.selected_array["frequency"]
    t = pt.xs()
    xx = np.lib.stride_tricks.sliding_window_view(x, 960)[::240]
    db = 10 * np.log10(1e-10 + (xx**2).mean(axis=1))
    env = gaussian_filter1d(db, 2)
    active = np.flatnonzero(env > np.percentile(env, 95) - 22)
    if len(active) < 4:
        return {}
    l, h = active[0], active[-1] + 1
    gaps = np.diff(active)
    pauses = gaps[gaps >= 15] - 1
    peaks = find_peaks(
        env[l:h], distance=10, prominence=3, height=np.percentile(env, 95) - 18
    )[0]
    out = dict(
        pause_fraction=pauses.sum() / (h - l),
        pauses_s=(pauses * 0.01).tolist(),
        peaks_s=((peaks + l) * 0.01 + 0.02).tolist(),
        peaks_per_sec=100 * len(peaks) / (h - l),
        rms_range=np.ptp(np.percentile(env[active], [10, 90])),
        voiced=np.mean(f > 0),
    )
    if (f > 0).sum() < 10:
        return out
    ii = np.flatnonzero(f > 0)
    hz = f[ii]
    st = 12 * np.log2(hz / 100)
    idx = np.clip(np.rint(t[ii] * 100 - 2).astype(int), 0, len(xx) - 1)
    energy = db[idx]
    power = abs(np.fft.rfft(xx[idx] * np.hanning(960))) ** 2
    bands = np.array(
        [
            10 * np.log10(1e-9 + power[:, a : 2 * a].mean(axis=1))
            for a in [10, 20, 40, 80, 160]
        ]
    )
    slope = np.arange(-2, 3) @ bands / 10
    hnr = s.to_harmonicity_cc(time_step=0.01, minimum_pitch=72)
    noise = np.interp(t[ii], hnr.xs(), hnr.values[0])
    noise[noise < -30] = np.nan

    def effect(u, v):
        a, b = np.percentile(u, [25, 75])
        if b - a < 0.4:
            return np.nan
        low = v[u <= a]
        high = v[u >= b]
        if min(np.isfinite(low).sum(), np.isfinite(high).sum()) < 4:
            return np.nan
        return np.nanmedian(high) - np.nanmedian(low)

    k = max(3, len(ii) // 5)
    speeds = []
    for group in np.split(st, np.where(np.diff(ii) > 1)[0] + 1):
        if len(group) >= 6:
            speeds.extend(np.diff(gaussian_filter1d(group, 2)) * 100)
    out.update(
        f0=np.median(hz),
        range_st=np.ptp(np.percentile(st, [10, 90])),
        ending_st=np.median(st[-k:]) - np.median(st[:-k]),
        ending_db=np.median(energy[-k:]) - np.median(energy[:-k]),
        slope=np.median(slope),
        hnr=np.nanmedian(noise) if np.isfinite(noise).any() else np.nan,
        hnr_by_pitch=effect(st, noise),
        slope_by_level=effect(energy, slope),
        pitch_by_level=effect(energy, st),
        speed_st_s=np.median(np.abs(speeds)) if speeds else np.nan,
        fast_st_s=np.percentile(np.abs(speeds), 90) if speeds else np.nan,
    )
    form = s.to_formant_burg(time_step=0.02, maximum_formant=5000)
    for n in range(1, 4):
        vals = np.array([form.get_value_at_time(n, u) for u in t[ii][::3]])
        if np.isfinite(vals).any():
            out["F" + str(n)] = np.nanmedian(vals)
    if s.duration > 0.25:
        c = call(s, "To PowerCepstrogram", 70, 0.01, 5000, 50)
        out["cpps"] = call(
            c,
            "Get CPPS",
            True,
            0.02,
            0.0005,
            70,
            320,
            0.05,
            "Parabolic",
            0.001,
            0.05,
            "Straight",
            "Robust",
        )
    return out


def clean(x):
    return {
        k: (
            [round(float(i), 3) for i in v]
            if isinstance(v, list)
            else round(float(v), 4)
        )
        for k, v in x.items()
        if isinstance(v, list) or np.isfinite(v)
    }


if __name__ == "__main__":
    folder2.mkdir(exist_ok=True)
    ids = set(bank_data()["ids"])
    rows = json.loads((p / "lines.json").read_text())
    for r in sorted(rows, key=lambda a: a["id"] not in ids):
        dst = folder2 / (r["id"] + ".json")
        if dst.exists():
            continue
        write_json(
            dst,
            dict(**r, training=r["id"] in ids, metrics=clean(describe(original(r)))),
        )
keys = dict(
    range_st=2,
    ending_st=2,
    ending_db=3,
    slope=2,
    hnr=3,
    cpps=2,
    hnr_by_pitch=2,
    slope_by_level=1.5,
    pitch_by_level=1.5,
    speed_st_s=4,
    fast_st_s=10,
    rms_range=3,
    pause_fraction=0.1,
    peaks_per_sec=1,
)


@lru_cache(None)
def metrics(i):
    return json.loads((folder2 / (i + ".json")).read_text())["metrics"]


def judge(r, x, y):
    q = assess(r, x, y)
    if "neighbors" not in q:
        return q
    a = (
        metrics(r["id"])
        if (folder2 / (r["id"] + ".json")).exists()
        else clean(describe(x))
    )
    b = clean(describe(y))
    pool = [metrics(i) for i in q["neighbors"]]
    errors = {}
    for k, floor in keys.items():
        values = [z[k] for z in pool if k in z]
        if k not in a or k not in b or len(values) < 7:
            continue
        med = np.median(values)
        scale = max(floor, 1.4826 * np.median(abs(np.array(values) - med)))
        errors[k] = round(
            float((0.7 * abs(b[k] - a[k]) + 0.3 * abs(b[k] - med)) / scale), 3
        )
    loss = float(np.mean(np.minimum(3, list(errors.values())))) if errors else 3.0
    q.update(
        errors=errors,
        metrics=b,
        loss=round(loss, 4),
        quality=round(q["quality"] - 0.09 * loss, 4),
        ok=bool(q["ok"] and len(errors) >= 9 and loss < 1.6),
    )
    return q
