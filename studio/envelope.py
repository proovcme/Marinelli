from voice_match import *
import json
from scipy.ndimage import gaussian_filter1d

src = base / "voices/M-2024/cast/short/season-vc"
out = src.parent / "envelope-v1"
out.mkdir(exist_ok=True)
edges = [80, 160, 250, 400, 630, 1000, 1600, 2500, 4000, 6400]


def extract(f):
    x, s = sf.read(f)
    if s != 16000:
        x = resample_poly(x, 16000, s)
    fr = np.lib.stride_tricks.sliding_window_view(x, 800)[::160]
    power = abs(np.fft.rfft(fr * np.hanning(800), 1600)) ** 2
    bands = np.stack(
        [power[:, a // 10 : b // 10].sum(axis=1) for a, b in zip(edges, edges[1:])],
        axis=1,
    )
    rms = 10 * np.log10(1.0e-10 + (fr**2).mean(axis=1))
    pitch = pm.Sound(x, sampling_frequency=16000).to_pitch(
        time_step=0.01, pitch_floor=72, pitch_ceiling=320
    )
    hz = np.interp(
        0.025 + 0.01 * np.arange(len(fr)), pitch.xs(), pitch.selected_array["frequency"]
    )
    mask = (hz > 75) & (rms > np.percentile(rms, 90) - 22)
    # Whispered dialogue may have no measurable fundamental frequency.
    if not mask.any():
        return np.empty((0, 6)), np.empty((0, len(edges) - 1))
    rel = (rms - np.percentile(rms[mask], 90)) / 10
    st = np.log2(hz.clip(min=72) / 130)
    y = 10 * np.log10(1e-7 + bands / bands.sum(axis=1, keepdims=True).clip(min=1e-9))
    design = np.stack([np.ones(len(fr)), st, rel, st * rel, st**2, rel**2], axis=1)
    return design[mask], y[mask]


def fit(rows):
    x, y = map(
        np.vstack, zip(*[(x / np.sqrt(len(x)), y / np.sqrt(len(y))) for x, y in rows])
    )
    return np.linalg.solve(x.T @ x + 0.1 * np.eye(x.shape[1]), x.T @ y)


def error(x, y, w):
    return float(np.mean(abs(y - x[:, : len(w)] @ w)))


def train():
    files = {
        e: [src / a["file"] for a in json.loads((src / f"e{e}.json").read_text())]
        for e in range(1, 9)
    }
    sets = {e: [extract(f) for f in fs] for e, fs in files.items()}
    train = sum([sets[i] for i in range(1, 7)], [])
    assert min(len(x) for x, y in train) > 5
    weights = [fit([(x[:, :n], y) for x, y in train]) for n in [1, 2, 3, 6]]

    def score(e):
        return np.array([[error(x, y, w) for w in weights] for x, y in sets[e]])

    val = score(7)
    k = int(val.mean(0).argmin())
    test = score(8)
    print(
        "validation",
        val.mean(0),
        "test",
        test.mean(0),
        "wins",
        sum(test[:, k] < test[:, 0]),
        "k",
        k,
    )
    np.save(out / "weights.npy", weights[k])
    info = dict(
        files={e: [f.name for f in fs] for e, fs in files.items()},
        bands=edges,
        training=[1, 2, 3, 4, 5, 6],
        validation=7,
        test=8,
        models=["constant", "pitch", "pitch+level", "quadratic"],
        choice=k,
        validation_mae=val.tolist(),
        test_mae=test.tolist(),
    )
    (out / "split.json").write_text(json.dumps(info, indent=2))


if __name__ == "__main__":
    train()
