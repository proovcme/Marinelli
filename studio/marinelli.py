from voice_match import *
import json

folder = base / "voices/M-2024/cast/short"


@lru_cache(None)
def actors():
    samples = [np.load(folder / (key + ".npy")) for key in ("short", "soft", "decl")]
    for left, right in [
        (41.024, 45.337),
        (46.824, 50.924),
        (52.324, 57.157),
        (57.191, 62.974),
        (2294.77, 2299.26),
        (2147.7, 2151.58),
    ]:
        samples.append(source(dict(start=left, end=right))[0])
    return np.stack(samples)


def identity(x):
    v = features(x, 24000)[0]
    sims = actors() @ v
    return round(float(0.5 * np.median(sims[:3]) + 0.5 * np.median(sims[3:])), 4)


if __name__ == "__main__":
    for key in ["same/natural", "conversational/mix", "studio/archive-before-natural"]:
        print(
            key,
            [
                identity(sf.read(p / key / "parts/short" / (i + ".wav"))[0])
                for i in ["0000", "0002", "0003"]
            ],
        )
    for f in (p / "studio/takes/0004").glob("*.wav"):
        print(f.name, identity(sf.read(f)[0]))


def delivery(original, w):
    # Compare emphasis and pauses by position within each phrase.
    from scipy.ndimage import gaussian_filter1d

    def shape(x):
        frames = x[: len(x) // 240 * 240].reshape(-1, 240)
        rms = np.sqrt(gaussian_filter1d(np.mean(frames**2, axis=1), 3))
        level = 20 * np.log10(1.0e-7 + rms)
        level -= np.percentile(level, 88)
        active = np.flatnonzero(level > -15)
        if len(active) < 9:
            return None
        lo, hi = active[0], active[-1]
        pos = np.linspace(lo, hi, 40)
        intensity = np.interp(pos, np.arange(len(level)), level.clip(-22, 5))
        f = pm.Sound(x, sampling_frequency=24000).to_pitch(
            time_step=0.01, pitch_floor=72, pitch_ceiling=320
        )
        hz = f.selected_array["frequency"]
        mask = hz > 0
        if mask.sum() < 10:
            return None
        curve = np.interp(
            pos, 100 * f.xs()[mask], gaussian_filter1d(12 * np.log2(hz[mask]), 3)
        )
        return curve, intensity, (hi - lo) * 0.01

    a, b = shape(original), shape(w)
    if a is None or b is None:
        return dict(penalty=0, measured=False)
    f, e, dur = a
    g, h, spoken = b
    delta = float(np.mean(abs((f - np.median(f)) - (g - np.median(g)))))
    level = float(np.mean(abs(e - h)))
    pauses = float(np.mean((e < -15) != (h < -15)))
    length = float(abs(np.log(spoken / dur)))
    penalty = (
        0.012 * min(delta, 8) + 0.006 * level + 0.08 * pauses + 0.08 * min(length, 1)
    )
    return dict(
        penalty=round(penalty, 4),
        measured=True,
        curve_st=round(delta, 2),
        level_db=round(level, 2),
        pause_mismatch=round(pauses, 3),
        duration_ratio=round(float(spoken / dur), 3),
    )
