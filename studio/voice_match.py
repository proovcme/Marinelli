import os
from pathlib import Path
import numpy as np, soundfile as sf, parselmouth as pm, sherpa_onnx as sh
from scipy.signal import resample_poly
from functools import lru_cache

base = Path(os.environ["MARINELLI_DATA"])
p = Path(os.environ["MARINELLI_JOB"])
model = sh.SpeakerEmbeddingExtractor(
    sh.SpeakerEmbeddingExtractorConfig(
        model=str(Path(__file__).with_name("speaker.onnx")), num_threads=2
    )
)


def features(w, sr):
    x = resample_poly(w, 16000, sr).astype("f") if sr != 16000 else w.astype("f")
    s = model.create_stream()
    s.accept_waveform(16000, x)
    s.input_finished()
    v = np.array(model.compute(s))
    v /= max(np.linalg.norm(v), 1e-8)
    pitch = pm.Sound(x, sampling_frequency=16000).to_pitch(
        time_step=0.01, pitch_floor=72, pitch_ceiling=320
    )
    f = pitch.selected_array["frequency"]
    mask = f > 0
    f = f[mask]
    hz = float(np.median(f)) if len(f) >= 10 else 0
    curve = (
        np.interp(
            np.linspace(0.05, 0.95, 6), np.linspace(0, 1, len(f)), 12 * np.log2(f / hz)
        )
        if hz
        else np.zeros(6)
    )
    frames = np.lib.stride_tricks.sliding_window_view(x, 640)[::160]
    frames = frames[
        np.mean(frames**2, axis=1) >= np.percentile(np.mean(frames**2, axis=1), 40)
    ]
    spectrum = abs(np.fft.rfft(frames * np.hanning(640))) ** 2
    bands = np.array(
        [
            np.median(np.sum(spectrum[:, a:b], axis=1))
            for a, b in zip(
                [4, 10, 20, 40, 80, 120, 160], [10, 20, 40, 80, 120, 160, 240]
            )
        ]
    )
    db = 10 * np.log10(1e-10 + bands)
    return v, hz, curve, db - db.mean()


def compare(a, b):
    v, h, c, d = a
    u, k, e, f = b
    cosine = float(v @ u)
    delta = abs(12 * np.log2(h / k)) if h * k else 0
    contour = np.mean(abs(c - e)) if h * k else 0
    spectral = np.mean(abs(d - f))
    return dict(
        sim=round(cosine, 3),
        hz=round(k, 1),
        original=round(h, 1),
        semitones=round(float(delta), 2),
        contour=round(float(contour), 2),
        bands_db=round(float(spectral), 2),
        score=round(
            float(
                cosine
                - 0.027 * min(delta, 9)
                - 0.014 * min(contour, 6)
                - 0.009 * min(spectral, 12)
            ),
            4,
        ),
    )


def source(r):
    return features(
        *sf.read(
            p / "center.wav", start=int(16000 * r["start"]), stop=int(16000 * r["end"])
        )
    )


@lru_cache(None)
def ref(name):
    root = base / "voices" / "M-2024-ab" if name == "short" else p / "mac-test"
    return root / name, features(*sf.read(root / (name + ".wav")))


def choose(r, a):
    scores = {
        name: compare(a, ref(name)[1])["score"]
        for name in ["short", "opening", "soft", "decl"]
    }
    if r["cue"] < 3:
        return ["opening", "opening"]
    return sorted(scores, key=scores.get, reverse=True)[:2]


if __name__ == "__main__":
    import json

    a = source(json.loads((p / "mac.json").read_text())[0])
    for f in [p / "win-test-0000.wav", *sorted((p / "mac-test").glob("*[0-9].wav"))]:
        print(f.name, compare(a, features(*sf.read(f))))


def tune(w, sr, a, stats):
    from parselmouth.praat import call

    if not stats["hz"] or not stats["original"] or stats["semitones"] < 0.7:
        return None
    sound = pm.Sound(w, sampling_frequency=sr)
    man = call(sound, "To Manipulation", 0.01, 72, 320)
    tier = call(man, "Extract pitch tier")
    ratio = float(np.clip(stats["original"] / stats["hz"], 0.89, 1.19))
    call(tier, "Multiply frequencies", sound.xmin, sound.xmax, ratio)
    call([tier, man], "Replace pitch tier")
    y = call(man, "Get resynthesis (overlap-add)").values[0].copy()
    y /= max(1, np.max(abs(y)) / 0.96)
    return y, compare(a, features(y, sr))
