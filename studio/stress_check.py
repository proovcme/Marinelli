"""Flag weak accents using an independent Russian reading. Never rewrite words."""

from voice_match import p, sf, np, resample_poly
from scipy.fft import dct
from scipy.spatial.distance import cdist
from scipy.ndimage import gaussian_filter1d
from functools import lru_cache
import json


def describe(x, s):
    x = resample_poly(x, 16000, s)
    win = np.lib.stride_tricks.sliding_window_view(x, 640)[::320]
    power = abs(np.fft.rfft(win * np.hanning(640))) ** 2
    b = np.unique(np.rint(np.geomspace(3, 280, 30)).astype(int))
    spec = np.log(1.0e-9 + np.add.reduceat(power, b, axis=1))
    m = dct(spec, type=2, norm="ortho", axis=1)[:, 1:13]
    m = (m - m.mean(axis=0)) / (m.std(axis=0) + 1.0)
    rms = 10 * np.log10(1.0e-9 + np.mean(win**2, axis=1))
    rms = gaussian_filter1d(rms, 1.3)
    return m, rms - np.percentile(rms, 85)


@lru_cache(4)
def anchor(i):
    path = p / "studio" / "stress" / (i + ".json")
    if not path.exists():
        return None
    return (*describe(*sf.read(path.with_suffix(".wav"))), json.loads(path.read_text()))


def check(i, x):
    data = anchor(i)
    if not data or not data[2]:
        return {}
    m, a, t = data
    n, b = describe(x, 24000)
    u, v = len(a), len(b)
    cost = cdist(m, n) / 4 + 0.075 * abs(
        np.maximum(a, -26)[:, None] - np.maximum(b, -26)
    )
    # Monotone alignment of the two Russian readings, in 20 ms frames.
    dist = np.full((u + 1, v + 1), np.inf)
    dist[0, 0] = 0
    for h in range(2, u + v + 1):
        l = np.arange(max(1, h - v), min(u, h - 1) + 1)
        j = h - l
        dist[l, j] = cost[l - 1, j - 1] + np.minimum(
            dist[l - 1, j - 1], 0.17 + np.minimum(dist[l, j - 1], dist[l - 1, j])
        )
    x1, y1 = u, v
    times = np.zeros(u, int)
    while x1 and y1:
        times[x1 - 1] = y1 - 1
        k = np.argmin(
            [dist[x1 - 1, y1 - 1], 0.17 + dist[x1 - 1, y1], 0.17 + dist[x1, y1 - 1]]
        )
        x1 -= int(k != 2)
        y1 -= int(k != 1)
    weak = []
    for pos in t:
        j = min(u - 1, round(pos * 50) + 1)
        h = times[j]
        local = b[max(0, h - 2) : h + 4].max()
        if local < -9 and local < a[max(0, j - 2) : j + 4].max() - 5:
            weak.append(round(h * 0.02, 2))
    return dict(
        weak=weak, marked=len(t), distance=round(float(dist[-1, -1] / max(u, v)), 3)
    )


if __name__ == "__main__":
    for path in sorted((p / "studio/parts/short").glob("*.wav"))[:10]:
        print(path.stem, check(path.stem, sf.read(path)[0]))
