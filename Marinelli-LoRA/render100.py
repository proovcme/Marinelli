"""Render locally, without contacting any media server."""

from pathlib import Path
import json, shutil, os, subprocess
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "studio"))
from stems import stem_mix
from cast import write_json


def finish(p, d, rows, signature):
    from sequence100 import optimize, repair_boundaries, repair_noisy_groups

    if not (d / "AI.ru.m4a").exists():
        repair_boundaries()
        repair_noisy_groups()
        optimize(commit=True)
    old = p / "studio"
    for r in rows:
        i = r["id"]
        role = r["voice"]
        part = Path("parts") / role / (i + ".wav")
        meta = Path("metadata") / (i + ".json")
        if role != "short":
            (d / part).parent.mkdir(exist_ok=True)
            for path in (part, meta):
                shutil.copy2(old / path, d / path)
        else:
            m = json.loads((d / meta).read_text())
            assert m["signature"] == signature and m["profile"] == "VoxCPM2-LoRA-100"
    job = json.loads((p / "job.json").read_text())
    audio = d / "AI.ru.m4a"
    if not audio.exists():
        from noise100 import apply

        apply(rows)
        from register import apply_register
        apply_register(d, rows)
        from expression import mix_levels

        levels = mix_levels(rows)
        write_json(d / "expression.json", levels)
        stem_mix(d, job, rows, levels=levels)
    qc = json.loads((d / "qc.json").read_text())
    assert len(rows) == len(qc)
    last = 0
    for r, x in zip(rows, qc):
        assert (
            r["id"] == x["id"]
            and last
            <= x["sample"]
            == round(r["start"] * 24000)
            < x["stop"]
            <= x["slot_end"]
        )
        last = x["stop"]
    dur = float(
        subprocess.check_output(
            [
                "ffprobe",
                "-v",
                "error",
                "-show_entries",
                "format=duration",
                "-of",
                "csv=p=0",
                audio,
            ]
        )
    )
    assert abs(dur - job["duration"]) < 0.2
    subprocess.run(
        ["ffmpeg", "-v", "error", "-xerror", "-i", audio, "-f", "null", "-"], check=True
    )
    write_json(d / "RENDERED", dict(duration=dur, signature=signature))
