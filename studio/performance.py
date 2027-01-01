from voice_match import *
from scipy.ndimage import gaussian_filter1d
from parselmouth.praat import call
import json

rate = 24000


def playline(w, ref, blocks, pitch_mix=0.62, level_mix=0.55):
    def pitch(x):
        f = pm.Sound(x, sampling_frequency=rate).to_pitch(
            time_step=0.01, pitch_floor=72, pitch_ceiling=320
        )
        hz = f.selected_array["frequency"]
        valid = hz > 0
        if valid.sum() < 12:
            return None
        y = np.log2(hz[valid])
        return f.xs()[valid], gaussian_filter1d(
            np.clip(y, np.median(y) - 0.38, np.median(y) + 0.38), 6
        )

    def env(x):
        n = rate // 100
        z = x[: len(x) // n * n].reshape(-1, n)
        db = 10 * np.log10(1e-8 + gaussian_filter1d(np.mean(z**2, axis=1), 8))
        return np.arange(len(db)) * 0.01, db - np.percentile(db, 75)

    out = np.zeros(len(ref))
    f1, f2 = pitch(w), pitch(ref)
    for a, b, c, d in blocks:
        y = w[round(a * rate) : round(b * rate)]
        snd = pm.Sound(y, sampling_frequency=rate)
        man = call(snd, "To Manipulation", 0.01, 72, 320)
        tier = call(man, "Extract pitch tier")
        if f1 and f2:
            for t in np.arange(0, b - a, 0.02):
                delta = np.interp(c + t * (d - c) / (b - a), *f2) - np.interp(
                    a + t, *f1
                )
                call(
                    tier,
                    "Multiply frequencies",
                    float(t),
                    float(t + 0.02),
                    float(2 ** np.clip(delta * pitch_mix, -0.155, 0.155)),
                )
        call([tier, man], "Replace pitch tier")
        dur = call("Create DurationTier", "tempo", 0.0, snd.xmax)
        call(dur, "Add point", snd.xmax / 2, (d - c) / (b - a))
        call([dur, man], "Replace duration tier")
        z = (
            call(man, "Get resynthesis (overlap-add)")
            .values[0]
            .copy()[: round(d * rate) - round(c * rate)]
        )
        k = round(c * rate)
        z = z[: len(out) - k]
        t = np.arange(len(z)) / rate
        db = np.interp(t + c, *env(ref)) - np.interp(t * (b - a) / (d - c) + a, *env(w))
        z *= 10 ** (np.clip(db * level_mix, -3, 3) / 20)
        z[:192] *= np.linspace(0, 1, 192)
        z[-192:] *= np.linspace(1, 0, 192)
        out[k : k + len(z)] = z
    return out


if __name__ == "__main__":
    rows = json.loads((p / "mac.json").read_text())[:3]
    folder = p / "scene"
    samples = [p / "speech/0000.wav", folder / "0002-118.wav", folder / "0003-57.wav"]
    maps = [
        [(0, 1.37, 0.12, 1.74), (1.44, 3.22, 2.01, 3.97), (3.22, 5.42, 4.36, 6.56)],
        [(0, 2.72, 0.35, 3.71)],
        [(0, 3.52, 0.07, 4.04)],
    ]
    for r, f, blocks in zip(rows, samples, maps):
        w, s = sf.read(f)
        ref = resample_poly(
            sf.read(
                p / "center.wav",
                start=int(16000 * r["start"]),
                stop=int(16000 * r["end"]),
            )[0],
            3,
            2,
        )
        z = playline(w, ref, blocks)
        z *= min(0.94 / max(abs(z)), 0.10 / z.std())
        print(r["id"], compare(features(ref, rate), features(z, rate)))
        sf.write(folder / (r["id"] + "-acted.wav"), z, rate)
