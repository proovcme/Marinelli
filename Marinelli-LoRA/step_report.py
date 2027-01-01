import os

"""Reassemble paired listening tests only if the repeat reproduced step 200."""

from pathlib import Path
import os, json
import numpy as np
import soundfile as sf
import mlx.core as mx
import parselmouth as pm

root = Path(__file__).resolve().parents[1]
os.chdir(root / "studio")
from vox_compare import clip, sr, scenes

local = root / "Marinelli-LoRA/local"
run = local / "steps"
a, b = [
    mx.load(str(f))
    for f in [run / "step-0200.safetensors", local / "v1/best.safetensors"]
]
assert a.keys() == b.keys() and all(mx.array_equal(a[k], b[k]).item() for k in a)
dest = root / "studio/compare/LoRA/steps"
dest.mkdir(exist_ok=True, parents=True)


def contour(f, original):
    if original:
        spans = [(0.82, 1.43), (6.66, 7.65)]
    else:
        words = json.loads(f.with_suffix(".asr.json").read_text())["words"]
        spans = [(words[0][1], words[2][1]), (words[-4][1], words[-1][2])]
    snd = pm.Sound(str(f)).convert_to_mono()
    pitch = snd.to_pitch(time_step=0.01, pitch_floor=70, pitch_ceiling=320)
    hz = pitch.selected_array["frequency"]
    return [
        round(
            float(
                np.median(hz[(pitch.xs() >= start) & (pitch.xs() <= end) & (hz > 0)])
            ),
            1,
        )
        for start, end in spans
    ]


for scene in ["answer", "speech"]:
    files = [scenes[scene][0]]
    if scene == "answer":
        print("it", contour(files[0], True))
    for n, folder in [
        (0, Path(os.environ["MARINELLI_JOB"]) / "vox-trials"),
        (40, run / "40"),
        (100, run / "100"),
        (160, run / "160"),
        (200, local / "v1/test"),
    ]:
        f = folder / scene / "guided-357.wav"
        row = json.loads(f.with_suffix(".json").read_text())
        print(
            scene,
            n,
            row["scene"],
            row["bank"],
            row["agreement"],
            row["seconds"],
            row["delivery"]["curve_st"],
            contour(f, False) if scene == "answer" else "",
        )
        files.append(f)
    settings = [
        json.loads(f.with_suffix(".settings.json").read_text()) for f in files[1:]
    ]
    for key in ("seed", "mode", "conditioning", "text", "sr"):
        assert all(m[key] == settings[0][key] for m in settings), key
    clips = [clip(f) for f in files]
    g = min(1.0, 0.96 / max(max(abs(x)) for x in clips))
    sf.write(
        dest / ("Marinelli-" + scene + "-IT-0-40-100-160-200.wav"),
        np.concatenate([np.r_[x * g, np.zeros(sr // 2)] for x in clips]),
        sr,
        subtype="PCM_24",
    )
