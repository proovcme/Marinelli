from voice_match import *
import json


def track(w, sr):
    f = pm.Sound(w, sampling_frequency=sr).to_pitch(
        time_step=0.01, pitch_floor=72, pitch_ceiling=320
    )
    x = f.selected_array["frequency"]
    m = x > 0
    if m.sum() < 25:
        return None
    vals = x[m]
    return (
        np.array([np.median(v) for v in np.array_split(vals, 5)]),
        np.median(vals),
        float(m.mean()),
    )


def audit(orig, w):
    a = track(orig, 24000)
    b = track(w, 24000)
    if a is None or b is None:
        return dict(reliable=False, flag=True, reason="insufficient voiced frames")
    x, f, r = a
    y, g, s = b
    delta = abs(12 * np.log2(g / f))
    local = abs(12 * np.log2(y / x))
    trusted = bool(min(r, s) > 0.22 and max(x) / min(x) < 2.4 and max(y) / min(y) < 2.4)
    severe = bool(delta > 2.5 or np.median(local) > 3.0 or sum(local > 4.5) >= 2)
    return dict(
        reliable=trusted,
        flag=bool(severe or not trusted),
        original=round(float(f), 1),
        dub=round(float(g), 1),
        delta=round(float(delta), 2),
        segments=np.round(local, 1).tolist(),
        error=round(float(0.6 * delta + 0.4 * np.median(local)), 2),
    )


def inspect(r):
    orig = resample_poly(
        sf.read(
            p / "center.wav",
            start=round(r["start"] * 16000),
            stop=round(r["end"] * 16000),
        )[0],
        3,
        2,
    )
    w, s = sf.read(p / "studio/parts" / r["voice"] / (r["id"] + ".wav"))
    return audit(orig, w)


if __name__ == "__main__":
    for r in json.loads((p / "lines.json").read_text()):
        if (p / "studio/metadata" / (r["id"] + ".json")).exists():
            a = inspect(r)
            print(
                r["id"],
                a.get("original"),
                a.get("dub"),
                a.get("delta"),
                a["flag"],
                a["reliable"],
            )
