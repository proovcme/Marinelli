import os
from pathlib import Path
import json, re

bank = Path(os.environ["MARINELLI_DATA"]) / "voices/M-2024/cast/short/season-vc"
p = Path(
    json.load(open(Path(os.environ["MARINELLI_JOB"]) / "job.json"))["source"]
).parent
srt = next(p.glob("*E08*.rus.srt")).read_text(encoding="utf-8-sig")
subs = {}
for a, b, c, d, txt in re.findall(
    r"(\d+):(\d+):(\d+),(\d+) --> [^\n]+\n(.+?)(?:\n\n|\Z)", srt, re.S
):
    subs[int(a) * 3600000 + int(b) * 60000 + int(c) * 1000 + int(d)] = re.sub(
        "<[^>]*>", "", " ".join(txt.split())
    )
rows = json.loads((bank / "e8.json").read_text())
if __name__ == "__main__":
    for i, r in enumerate(rows):
        print(
            i,
            r["start"],
            round(r["hz"]),
            r["similarity"],
            subs.get(round(r["start"] * 1000)),
        )

cases = {
    "nation": (237796, 0, 4.6, 1.80, 3),
    "danger": (514440, -0.07, 3.98, 2.49, 4),
    "air": (2062252, 0.18, 3.53, 1.37, 5),
}
seeds = [357, 118, 911]
work = Path("local/e08").resolve()


def inputs():
    import subprocess

    work.mkdir(exist_ok=True)
    prompts = json.loads((work / "prompts.json").read_text())
    for name, (ms, lo, hi, _, _) in cases.items():
        it = prompts[name]
        f = work / (name + ".wav")
        if not f.exists():
            subprocess.run(
                [
                    "ffmpeg",
                    "-nostdin",
                    "-loglevel",
                    "error",
                    "-ss",
                    str(ms / 1000 + lo),
                    "-i",
                    str(next(p.glob("*E08*.mkv"))),
                    "-t",
                    str(hi - lo),
                    "-map",
                    "0:a:0",
                    "-af",
                    "pan=mono|c0=FC",
                    "-ar",
                    "16000",
                    str(f),
                ],
                check=True,
            )
        yield name, (f, None, it, subs[ms])
