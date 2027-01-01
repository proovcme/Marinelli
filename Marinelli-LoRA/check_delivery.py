"""Measure changes across adjacent lines. Use isolated rendered stems by default."""

import argparse
import json
from pathlib import Path
import numpy as np
import parselmouth as pm
import soundfile as sf


def pitch(audio, rate):
    f = (
        pm.Sound(audio, sampling_frequency=rate)
        .to_pitch(time_step=0.01, pitch_floor=72, pitch_ceiling=320)
        .selected_array["frequency"]
    )
    voiced = f[f > 0]
    if len(voiced) >= 20:
        return float(12 * np.log2(np.median(voiced)))
    return np.nan


def measure(root, parts):
    rows = json.loads((root / "lines.json").read_text())
    versions = [root / "studio", root / "lora100"]
    tracks = [root / "center.wav"]
    if not parts:
        tracks += [v / "tracks/short.flac" for v in versions]
    last = None
    deltas = []
    for r in rows:
        key = r["id"]
        paths = [v / "parts/short" / (key + ".wav") for v in versions] if parts else []
        if (
            r["voice"] != "short"
            or r.get("uncertain")
            or any(not f.exists() for f in paths)
        ):
            last = None
            continue
        values = []
        for f in tracks:
            rate = sf.info(f).samplerate
            values.append(
                pitch(
                    *sf.read(
                        f, start=round(rate * r["start"]), stop=round(rate * r["end"])
                    )
                )
            )
        values.extend(pitch(*sf.read(f)) for f in paths)
        values = np.array(values)
        if last and r["start"] - last[0]["end"] <= 2:
            delta = values - last[1]
            if np.isfinite(delta).all() and 2 <= abs(delta[0]) <= 12:
                deltas.append((last[0]["id"], key, *delta.tolist()))
        last = r, values
    if not deltas:
        raise ValueError("No comparable transitions")
    for j, v in enumerate(versions, 3):
        hit = sum(x[2] * x[j] > 0 for x in deltas)
        error = np.median([abs(x[2] - x[j]) for x in deltas])
        print(
            v.name,
            "direction",
            hit,
            "/",
            len(deltas),
            "median absolute change error (semitones)",
            round(error, 2),
        )
    return deltas


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("job", type=Path)
    parser.add_argument(
        "--parts", action="store_true", help="Compare takes before time fitting"
    )
    args = parser.parse_args()
    measure(args.job, args.parts)
