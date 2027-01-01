from voice_match import *
from cast import Cast, root, write_json
from f0check import audit, track
from marinelli import delivery
import json

folder = root / "short"
file = folder / "registers-v1.npz"


def original(r):
    return resample_poly(
        sf.read(
            p / "center.wav",
            start=round(r["start"] * 16000),
            stop=round(r["end"] * 16000),
        )[0],
        3,
        2,
    )


def build():
    c = Cast()
    data = []
    for r in json.loads((p / "lines.json").read_text()):
        dur = r["end"] - r["start"]
        if r["voice"] != "short" or r.get("uncertain") or dur < 1.85 or r["start"] < 65:
            continue
        x = original(r)
        tr = track(x, 24000)
        if tr is None or tr[2] < 0.34 or max(tr[0]) / min(tr[0]) > 2.2:
            continue
        v, h, _, b = features(x, 24000)
        m = c.match(v, dur)
        if m["match"] == "short" and h:
            data.append((r["id"], dur, v, h, b))
    ids, dur, v, h, b = map(np.array, zip(*data))
    print(len(ids), sum(dur), np.percentile(h, [0, 25, 50, 75, 100]), ids[:10])
    np.savez(file, ids=ids, dur=dur, v=v, h=h, b=b)
    write_json(
        file.with_suffix(".json"),
        dict(ids=ids.tolist(), seconds=sum(dur), hz=h.tolist(), episode=p.name),
    )


if __name__ == "__main__":
    build()


@lru_cache(None)
def bank_data():
    with np.load(file) as z:
        return dict(z)


def assess(r, x, y):
    z = bank_data()
    a = audit(x, y)
    if not a.get("original"):
        return dict(pitch=a, quality=-1, ok=False)
    dist = abs(12 * np.log2(z["h"] / a["original"]))
    idx = np.where(z["ids"] != r["id"])[0]
    idx = idx[np.argsort(dist[idx])[:15]]
    center = np.median(z["v"][idx], axis=0)
    center /= np.linalg.norm(center)
    bands = z["b"][idx]
    v, h, _, b = features(y, 24000)
    sim = float(v @ center)
    spectral = float(
        np.median(
            abs(b - np.median(bands, axis=0))
            / np.maximum(2, np.median(abs(bands - np.median(bands, axis=0)), axis=0))
        )
    )
    act = delivery(x, y)
    quality = (
        sim - 0.035 * min(spectral, 4) - act["penalty"] - 0.035 * min(a["error"], 10)
    )
    return dict(
        pitch=a,
        quality=round(quality, 4),
        similarity=round(sim, 4),
        spectral=round(spectral, 3),
        delivery=act,
        neighbors=z["ids"][idx].tolist(),
        ok=bool(not a["flag"] and sim >= 0.30 and dist[idx[4]] < 3 and act["measured"]),
    )
