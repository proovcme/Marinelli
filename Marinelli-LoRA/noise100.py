"""Attenuate synthetic room/background sound on speech only, never on the original bed."""

import hashlib, json, os, sys, time
from pathlib import Path
import numpy as np
from scipy import signal
from scipy.ndimage import gaussian_filter1d
import sherpa_onnx as sh
import soundfile as sf

root = Path(__file__).resolve().parent
p = Path(os.environ["MARINELLI_JOB"]).resolve()
d = p / "lora100"
folder = d / "isolation"
folder.mkdir(exist_ok=True)
model = root / "local/dpdfnet2_48khz_hr.onnx"
assert (
    hashlib.sha256(model.read_bytes()).hexdigest()
    == "0b399f8a58dc4d70d8cd97541f5c39869406145193b957d00a03b66070944928"
)
conf = sh.OfflineSpeechDenoiserConfig()
conf.model.dpdfnet.model = str(model)
conf.model.dpdfnet.attenuation_limit_db = 24
engine = sh.OfflineSpeechDenoiser(conf)


def env(x):
    return np.sqrt(
        gaussian_filter1d(
            np.mean(x[: len(x) // 120 * 120].reshape(-1, 120) ** 2, axis=1), 3
        )
        + 1e-10
    )


def clean(f):
    b = f.read_bytes()
    key = hashlib.sha256(b).hexdigest()
    a = folder / (key + ".wav")
    j = folder / (key + ".json")
    if a.exists() and j.exists():
        return a, json.loads(j.read_text())
    x, s = sf.read(f)
    assert s == 24000 and x.ndim == 1
    up = signal.resample_poly(np.pad(x, (4800, 4800)), 2, 1)
    raw = engine.run(up.astype("f"), 48000)
    y = signal.resample_poly(np.asarray(raw.samples), 1, 2)[4800 : 4800 + len(x)]
    assert y.shape == x.shape and np.isfinite(y).all()
    corr = float(np.corrcoef(x, y)[0, 1]) if np.std(y) > 0.0001 else 0
    before = env(x)
    after = env(y)
    ratio = np.percentile(after, 85) / np.percentile(before, 85)
    # If enhancement misclassifies projected speech, retain the original harmonics.
    if ratio < 0.3 or corr < 0.72:
        z = x
        method = "preserve"
    else:
        z = 0.09 * x + 0.91 * y / min(1.3, max(0.7, ratio))
        method = "isolate"
    # Soft expansion below speech level. Smooth over consonants; never hard gate.
    rms = env(z)
    level = np.percentile(rms, 88)
    gain = np.clip(rms / max(0.0001, 0.15 * level), 0.23, 1.0)
    gain = gaussian_filter1d(gain, 3)
    z = z * np.interp(np.arange(len(z)), np.arange(len(gain)) * 120 + 60, gain)
    z *= min(1.0, 0.96 / max(1e-8, max(abs(z))))
    if np.std(z) < 0.35 * np.std(x):
        z = x
        method = "preserve"
    stats = dict(
        method=method, corr=round(corr, 4), ratio=round(float(ratio), 4), source=key
    )
    tmp = folder / (key + f"-{os.getpid()}.wav")
    sf.write(tmp, z, s, subtype="PCM_16")
    tmp.replace(a)
    tmp = tmp.with_suffix(".json")
    tmp.write_text(json.dumps(stats))
    tmp.replace(j)
    return a, stats


def apply(rows):
    import shutil

    original = d / "unfiltered"
    original.mkdir(exist_ok=True)
    stats = {}
    for r in rows:
        i = r["id"]
        f = d / "parts" / r["voice"] / (i + ".wav")
        before = original / f.name
        if not before.exists():
            shutil.copy2(f, before)
        path, stats[i] = clean(before)
        tmp = f.with_suffix(".filter.wav")
        shutil.copyfile(path, tmp)
        tmp.replace(f)
    (d / "isolation.json").write_text(json.dumps(stats, indent=2))


if __name__ == "__main__":
    rows = json.loads((p / "lines.json").read_text())
    seen = set()
    while not (d / "sequence.json").exists():
        for r in rows:
            f = (
                (d if r["voice"] == "short" else p / "studio")
                / "parts"
                / r["voice"]
                / (r["id"] + ".wav")
            )
            if f.exists() and f not in seen:
                clean(f)
                seen.add(f)
        print(time.ctime(), len(seen), flush=True)
        if len(seen) == len(rows):
            break
        time.sleep(40)
