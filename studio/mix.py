"""Render a timed stereo overlay from a reviewed list of cues. Keep originals untouched."""

import json, wave, subprocess, re, sys
from pathlib import Path
import numpy as np

FF = "ffmpeg"


def ff(*args, raw=None):
    return subprocess.run(
        [FF, "-nostdin", "-v", "error", "-y", *map(str, args)],
        input=raw,
        stdout=subprocess.PIPE,
        check=True,
    ).stdout


def render(p):
    job = json.loads((p / "job.json").read_text())
    lines = json.loads((p / "lines.json").read_text())
    assert len({r["id"] for r in lines}) == len(lines)
    rate = 24000
    track = np.zeros(int(job["duration"] * rate), np.float32)
    report = []
    last = 0
    for i, r in enumerate(lines):
        assert re.fullmatch("[0-9]+", r["id"])
        src = p / "speech" / (r["id"] + ".wav")
        with wave.open(str(src)) as f:
            assert (
                f.getframerate() == rate
                and f.getsampwidth() == 2
                and f.getnchannels() == 1
            )
            w = np.frombuffer(f.readframes(f.getnframes()), "<i2").astype("f") / 32768
        w = w[int(rate * r.get("skip_seconds", 0)) :]
        if "keep_seconds" in r:
            w = w[: int(rate * r["keep_seconds"])]
        w -= w.mean()
        rms = np.sqrt(np.mean(w[: len(w) // 240 * 240].reshape(-1, 240) ** 2, axis=1))
        v = np.flatnonzero(rms > max(0.004, 0.045 * rms.max()))
        if len(v) < 8:
            raise ValueError("silent cue " + r["id"])
        w = w[max(0, v[0] - 4) * 240 : (v[-1] + 8) * 240]
        start = round(rate * r["start"])
        deadline = min(
            round(rate * (lines[i + 1]["start"] - 0.03))
            if i + 1 < len(lines)
            else len(track),
            round(rate * (r["end"] + 0.45)),
        )
        assert deadline > start >= last
        factor = max(1, len(w) / (deadline - start))
        if factor > 1:
            w = np.frombuffer(
                ff(
                    "-f",
                    "f32le",
                    "-ar",
                    rate,
                    "-ac",
                    1,
                    "-i",
                    "-",
                    "-af",
                    f"atempo={factor * 1.012}",
                    "-f",
                    "f32le",
                    "-",
                    raw=w.tobytes(),
                ),
                "<f4",
            ).copy()
        trim = max(0, len(w) - (deadline - start))
        w = w[: deadline - start]
        w *= min(0.12 / np.percentile(rms[v], 75), 0.88 / np.max(np.abs(w)))
        fade = min(220, len(w) // 2)
        w[:fade] *= np.linspace(0, 1, fade)
        w[-fade:] *= np.linspace(1, 0, fade)
        track[start : start + len(w)] = w
        last = start + len(w)
        report.append(
            dict(
                id=r["id"],
                start=r["start"],
                end=round(last / rate, 3),
                speed=round(factor, 2),
                trim_ms=round(trim / 24),
                review=bool(factor > 1.35 or trim > 480 or len(w) > rate * 8),
            )
        )
    (p / "qc.json").write_text(json.dumps(report, indent=2))
    print("lines", len(report), "review", [r for r in report if r["review"]])
    ff(
        "-f",
        "f32le",
        "-ar",
        rate,
        "-ac",
        1,
        "-i",
        "-",
        p / "ru.wav",
        raw=track.tobytes(),
    )
    # Restore the original center in longer gaps, with ramps around Russian cues.
    centers = []
    last = 0
    for r in lines + [dict(start=job["duration"] + 1)]:
        end = r["start"] - 0.16
        if end - last > 1.15:
            centers.append(
                f"between(t,{last:.3f},{end:.3f})*min(1,min((t-{last:.3f})/0.18,({end:.3f}-t)/0.18))"
            )
        last = r.get("end", 0) + 0.38
    gain = ".026+.50*(" + ("+".join(centers) or "0") + ")"
    ff(
        "-ss",
        job["start"],
        "-t",
        job["duration"],
        "-i",
        job["source"],
        "-i",
        p / "ru.wav",
        "-filter_complex",
        "[0:a:0]asplit[main][center];[center]pan=mono|c0=FC,volume='"
        + gain
        + "':eval=frame,pan=stereo|c0=c0|c1=c0[fc];[main]pan=stereo|c0=0.76*FL+0.38*SL+0.12*LFE|c1=0.76*FR+0.38*SR+0.12*LFE[bed];[1:a]pan=stereo|c0=c0|c1=c0[voice];[bed][voice][fc]amix=inputs=3:duration=longest:normalize=0,alimiter=limit=0.94:latency=1[a]",
        "-map",
        "[a]",
        "-t",
        job["duration"],
        "-c:a",
        "aac",
        "-b:a",
        "224k",
        "-metadata:s:a:0",
        "language=rus",
        "-metadata",
        "title=Русский AI",
        p / "AI.ru.m4a",
    )


if __name__ == "__main__":
    render(Path(sys.argv[1]))
