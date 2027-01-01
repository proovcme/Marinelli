from cast import *
import subprocess, re
from actor_model import bank_data

job = json.loads((p / "job.json").read_text())
dest = root / "short" / "season-vc"
dest.mkdir(exist_ok=True)
cast = Cast()
for ep, f in enumerate(sorted(Path(job["source"]).parent.glob("*.mkv")), 1):
    meta = dest / f"e{ep}.json"
    if meta.exists():
        continue
    if ep == 1:
        cues = [
            (r["start"], r["end"])
            for r in json.loads((p / "lines.json").read_text())
            if r["id"] in set(bank_data()["ids"])
        ]
        audio = p / "center.wav"
    else:

        def sec(a, b, c, d):
            return int(a) * 3600 + int(b) * 60 + int(c) + int(d) * 0.001

        cues = [
            (sec(*m[:4]), sec(*m[4:]))
            for m in re.findall(
                r"(\d+):(\d+):(\d+),(\d+) --> (\d+):(\d+):(\d+),(\d+)",
                f.with_suffix(".rus.srt").read_text(encoding="utf-8-sig"),
            )
        ]
        audio = dest / f"center{ep}.wav"
        subprocess.run(
            [
                "ffmpeg",
                "-nostdin",
                "-v",
                "error",
                "-y",
                "-i",
                str(f),
                "-map",
                "0:a:0",
                "-af",
                "pan=mono|c0=FC",
                "-ar",
                "16000",
                str(audio),
            ],
            check=True,
        )
    rows = []
    for a, b in cues:
        if b - a < 2.1 or b - a > 9:
            continue
        x, s = sf.read(audio, start=round(a * 16000), stop=round(b * 16000))
        if len(x) < 32000 or x.std() < 0.003:
            continue
        pitch = (
            pm.Sound(x, sampling_frequency=s)
            .to_pitch(time_step=0.01, pitch_floor=72, pitch_ceiling=320)
            .selected_array["frequency"]
        )
        if np.mean(pitch > 0) < 0.49:
            continue
        v, h, _, _ = features(x, s)
        hit = cast.match(v, b - a)
        if hit["match"] != "short" or hit["similarity"] < 0.58 or hit["margin"] < 0.12:
            continue
        name = f"e{ep}-{a:.3f}.wav"
        sf.write(dest / name, x, s)
        rows.append(dict(file=name, start=a, end=b, hz=h, **hit))
    write_json(meta, rows)
    print(ep, len(rows), sum(r["end"] - r["start"] for r in rows), flush=True)
    if ep != 1:
        audio.unlink()
