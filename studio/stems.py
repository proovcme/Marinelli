from mix import ff
import numpy as np
import wave, json, re, os, shutil, subprocess
from pathlib import Path

R = 24000


def stem_mix(p, job, lines, levels=None):
    folder = p / "tracks"
    folder.mkdir(exist_ok=True)
    n = round(job["duration"] * R)
    assert all(
        re.fullmatch("[a-zA-Z0-9_-]+", r["voice"]) and re.fullmatch("[0-9]{4}", r["id"])
        for r in lines
    )
    roles = sorted({r["voice"] for r in lines})
    report = []
    # Master is rebuilt from the actual decoded lossless stems.
    master = np.zeros(n, dtype="f")
    for role in roles:
        channel = np.zeros(n, dtype="<i2")
        last = 0
        for i, r in enumerate(lines):
            if r["voice"] != role:
                continue
            name = r["id"]
            src = p / "parts" / role / (name + ".wav")
            meta = json.loads((p / "metadata" / (name + ".json")).read_text())
            assert meta["id"] == name and meta["voice"] == role
            with wave.open(str(src)) as f:
                assert f.getparams()[:3] == (1, 2, R)
                w = (
                    np.frombuffer(f.readframes(f.getnframes()), "<i2").astype("f")
                    / 32768
                )
            start = round(R * r["start"])
            end = min(
                n,
                round(R * r["end"]),
                round(R * lines[i + 1]["start"]) if i + 1 < len(lines) else n,
            )
            assert last <= start < end
            last = end
            rms = np.sqrt(
                np.mean(w[: len(w) // 240 * 240].reshape(-1, 240) ** 2, axis=1)
            )
            v = np.flatnonzero(rms > max(0.003, 0.035 * rms.max()))
            if len(v) < 7:
                raise ValueError("silent " + name)
            left = max(0, v[0] - 6) * 240
            right = min(len(w), (v[-1] + 11) * 240)
            if meta["method"] == "dry":
                w = w[left:right]
            factor = max(1, len(w) / (end - start))
            if factor > 1.001:
                w = np.frombuffer(
                    ff(
                        "-f",
                        "f32le",
                        "-ar",
                        R,
                        "-ac",
                        1,
                        "-i",
                        "-",
                        "-af",
                        f"atempo={factor * 1.014}",
                        "-f",
                        "f32le",
                        "-",
                        raw=w.tobytes(),
                    ),
                    "<f4",
                ).copy()
            if len(w) > end - start + 240:
                # Preserve the last syllable even on very short lines.
                w = np.interp(
                    np.linspace(0, len(w) - 1, end - start), np.arange(len(w)), w
                ).astype("f")
            w = w[: end - start]
            assert len(w) > 1000 and np.isfinite(w).all() and np.std(w) > 0.0005, name
            db = (levels or {}).get(name, 0)
            w *= min(
                0.12 * 10 ** (db / 20) / np.percentile(rms[v], 75),
                0.88 / np.max(np.abs(w)),
            )
            w[:192] *= np.linspace(0, 1, 192)
            w[-192:] *= np.linspace(1, 0, 192)
            channel[start : start + len(w)] = np.rint(w * 32767).astype("<i2")
            report.append(
                dict(
                    id=name,
                    voice=role,
                    sample=start,
                    stop=start + len(w),
                    slot_end=end,
                    speed=round(factor, 3),
                    method=meta["method"],
                    review=bool(meta["review"] or factor > 1.35),
                )
            )
        tmp = folder / (role + ".partial.flac")
        ff(
            "-f",
            "s16le",
            "-ar",
            R,
            "-ac",
            1,
            "-i",
            "-",
            "-compression_level",
            2,
            tmp,
            raw=channel.tobytes(),
        )
        decoded = np.frombuffer(ff("-i", tmp, "-f", "s16le", "-"), "<i2")
        assert np.array_equal(channel, decoded), role
        tmp.replace(folder / (role + ".flac"))
        master += decoded / 32768.0
        del decoded, channel
    assert (
        len(report) == len(lines) and max(abs(master.min()), abs(master.max())) <= 1.0
    )
    (p / "qc.json").write_text(
        json.dumps(sorted(report, key=lambda r: r["sample"]), indent=2)
    )
    ff("-f", "f32le", "-ar", R, "-ac", 1, "-i", "-", p / "ru.wav", raw=master.tobytes())
    del master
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
    # Balanced expression keeps filter depth logarithmic for the whole episode.
    while len(centers) > 1:
        centers = [
            "(" + "+".join(centers[i : i + 2]) + ")" for i in range(0, len(centers), 2)
        ]
    gain = ".026+.50*(" + (centers[0] if centers else "0") + ")"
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
