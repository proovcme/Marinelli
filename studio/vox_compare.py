"""Loudness matched excerpts, retaining the natural timing of each model."""

from vox_trial import *
import subprocess, html

dest = Path("compare/VoxCPM2")
dest.mkdir(parents=True, exist_ok=True)
sr = 48000


def loud(x):
    a = subprocess.run(
        [
            "ffmpeg",
            "-nostdin",
            "-hide_banner",
            "-f",
            "f32le",
            "-ar",
            str(sr),
            "-ac",
            "1",
            "-i",
            "-",
            "-af",
            "loudnorm=print_format=json",
            "-f",
            "null",
            "-",
        ],
        input=x.astype("<f4").tobytes(),
        capture_output=True,
        check=True,
    )
    return float(
        json.loads("{" + a.stderr.decode().split("{")[-1].split("}")[0] + "}")[
            "input_i"
        ]
    )


def clip(f):
    from scipy.signal import resample_poly

    x, s = sf.read(f)
    if s != sr:
        x = resample_poly(x, sr, s)
    x = x.copy()
    x[:120] *= np.linspace(0, 1, 120)
    x[-120:] *= np.linspace(1, 0, 120)
    level = loud(x)
    if not np.isfinite(level):
        raise ValueError(f)
    return x * 10 ** ((-23 - level) / 20)
