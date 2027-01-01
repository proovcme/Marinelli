import os
import os, sys, time, json, fcntl, re, shutil, traceback

os.environ.update(HF_HUB_OFFLINE="1", OPENBLAS_NUM_THREADS="1")
from pathlib import Path

p = Path(os.environ["MARINELLI_JOB"])
d = p / "studio"
if (d / "DONE").exists() or (d / "PAUSE").exists():
    sys.exit()
lock = (d / "lock").open("a")
fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
import mlx.core as mx
from mlx_audio.tts.utils import load_model
from acting import *
from cast import Cast, write_json
from stress_check import check

cast = Cast()
mx.set_cache_limit(512 * 1024**2)
rows = json.loads((p / "lines.json").read_text())
from natural_pitch import playline as natural
from marinelli import identity, delivery

bank = base / "voices/M-2024/cast"
profile = json.loads((bank / "short/profile.json").read_text())


@lru_cache(maxsize=2)
def engine(name):
    return load_model(str(base / name))


def italian(r):
    if (p / "it.json").is_file():
        words = json.loads((p / "it.json").read_text())
        use = [(l, h, w) for l, h, w in words if r["start"] <= (l + h) / 2 < r["end"]]
        if use and use[0][0] >= r["start"] - 0.45 and use[-1][1] <= r["end"] + 0.45:
            return "".join(w for _, _, w in use).strip()
    else:
        items = [
            line.split(maxsplit=1)
            for line in (d / "it.partial").read_text().splitlines()
            if len(line.split()) >= 2
        ]
        for (t, text), (t1, _) in zip(items, items[1:]):
            if (
                abs(float(t) - r["start"]) < 0.56
                and r["end"] - 0.4 < float(t1) < r["end"] + 2.6
            ):
                return text
    return ""


def savewav(f, w):
    tmp = f.with_suffix(".partial.wav")
    sf.write(tmp, w, R, subtype="PCM_16")
    tmp.replace(f)


def read(f):
    w, sr = sf.read(f)
    assert sr == R
    return w


def run(r):
    i = r["id"]
    role = r["voice"]
    length = r["end"] - r["start"]
    home = d / "parts" / role
    home.mkdir(exist_ok=True)
    dest = home / (i + ".wav")
    meta = d / "metadata" / (i + ".json")
    if dest.exists() and meta.exists():
        return
    start = time.monotonic()
    if i in ("0000", "0002", "0003"):
        shutil.copyfile(p / "same/natural/parts/short" / (i + ".wav"), dest)
        write_json(
            meta,
            dict(
                id=i,
                voice=role,
                method="approved",
                start=r["start"],
                end=r["end"],
                levels=profile["levels"][int(i == "0003")],
                profile=profile["version"],
                review=False,
            ),
        )
        return
    raw, s = sf.read(
        p / "center.wav", start=round(r["start"] * 16000), stop=round(r["end"] * 16000)
    )
    orig = resample_poly(raw, 3, 2)
    a = features(orig, R)
    match = cast.match(a[0], length)
    lead = role == "short"
    anchors = [bank / profile["sample"]] if lead else cast.samples(role, a)
    anchor = anchors[0]
    v = np.load(anchor.with_suffix(".npy"))
    ap = analyse(orig)
    text = italian(r)
    reliable = length >= 1.15 and a[1] > 0 and not r.get("uncertain") and role != "P"
    scene = (
        not lead
        and reliable
        and length >= 1.85
        and 8 <= len(text) <= length * 26
        and len(text.split()) >= 2
        and (float(a[0] @ v) > 0.22 or match["match"] == role)
    )
    if scene:
        path = d / "refs" / i
        sf.write(path.with_suffix(".wav"), raw * 0.8 / max(abs(raw)), s)
        path.with_suffix(".txt").write_text(text)
    options = []
    candidates = d / "takes" / i
    candidates.mkdir(exist_ok=True)

    def consider(f, key, seed):
        w = read(f)
        if len(w) < 0.19 * R or np.std(w) < 0.004:
            return False
        try:
            stats = evaluate(w, a, v, ap, length, r["text"])
        except ValueError:
            return False
        try:
            accent = check(i, w)
            if accent:
                stats["stress"] = accent
                stats["rank"] -= 0.08 * len(accent["weak"]) / accent[
                    "marked"
                ] + 0.07 * max(0, accent["distance"] - 0.87)
        except Exception as exc:
            print("accent", i, repr(exc), flush=True)
        if lead:
            stats["actor"] = identity(w)
            stats["delivery"] = delivery(orig, w)
            stats["rank"] = (
                0.70 * stats["rank"]
                + 0.40 * stats["actor"]
                + 0.12 * stats["bank"]
                - stats["delivery"]["penalty"]
            )
        stats.update(file=f.name, ref=key, seed=seed)
        options.append(stats)
        return True

    baseline = p / "speech" / (i + ".wav")
    if not lead and baseline.exists():
        backup = candidates / "base.wav"
        if not backup.exists():
            shutil.copyfile(baseline, backup)
        consider(backup, "previous", None)
    retry = d / "takes" / i / "retry"
    offset = int(retry.read_text()) if retry.exists() else 0
    for n in range(10):
        if len(options) >= 5:
            break
        if (d / "PAUSE").exists():
            sys.exit()
        src = (
            path
            if scene and n in (0, 1, 3)
            else anchors[1]
            if n == 4 and len(anchors) > 1
            else anchor
        )
        seed = [57, 118, 357, 509, 975, 1206, 1901, 784, 110, 616][n] + offset * 10001
        key = src.stem
        f = candidates / (key + "-" + str(seed) + ".wav")
        if not f.exists():
            limit = min(224, max(58, int(length * 17 + 30), int(len(r["text"]) * 1.45)))
            mx.random.seed(seed)
            m = engine(profile["model"] if lead else "mlx-base")
            chunks = list(
                m.generate(
                    text=r["text"],
                    lang_code="Russian",
                    ref_audio=str(src.with_suffix(".wav")),
                    ref_text=src.with_suffix(".txt").read_text(),
                    temperature=0.64,
                    top_p=0.9,
                    max_tokens=limit,
                )
            )
            if not chunks or chunks[0].sample_rate != R:
                continue
            w = np.concatenate([np.asarray(x.audio).reshape(-1) for x in chunks])
            if (
                not np.isfinite(w).all()
                or len(w) / R >= limit * 0.079
                or np.std(w) < 0.004
            ):
                continue
            savewav(f, w)
        consider(f, key, seed)
    if len(options) < 5:
        retry.write_text(str(offset + 1))
        raise ValueError("missing takes " + i)
    options.sort(key=lambda t: t["rank"], reverse=True)
    best = options[0]
    x = read(candidates / best["file"])
    trials = []
    try:
        plan = blocks(x, orig, reliable)
        if lead:
            plan = [(a, b, c, min(e, c + 1.14 * (b - a))) for a, b, c, e in plan]
        l, h, c, e = plan[0]
        if reliable and h - l > 0.35 and (e - c) / (h - l) > 0.74:
            for pitch, volume in (
                profile["levels"] if lead else [(0.62, 0.55), (0.8, 0.7), (1.0, 1.0)]
            ):
                y = (natural if lead else playline)(x, orig, plan, pitch, volume)
                if not np.isfinite(y).all() or np.std(y) < 0.002 or max(abs(y)) > 2.5:
                    continue
                score = compare(a, features(y, R))
                if score["sim"] < best["sim"] - 0.10:
                    continue
                ev = measure(y)[3]
                eo = measure(orig)[3]
                b = 20 * np.log10(1e-6 + ev)
                g = 20 * np.log10(1e-6 + eo)
                b -= np.percentile(b, 75)
                g -= np.percentile(g, 75)
                mask = (b > -18) & (g > -18)
                error = float(np.mean(abs(b[mask] - g[mask]))) if mask.any() else 18.0
                score.update(levels=[pitch, volume], rms_error=round(error, 3))
                if lead:
                    score["actor"] = identity(y)
                    score["delivery"] = delivery(orig, y)
                    score["score"] -= score["delivery"]["penalty"]
                trials.append(
                    (
                        score["score"]
                        - 0.012 * error
                        - 0.024 * (pitch - 0.62)
                        + 0.5 * score.get("actor", 0),
                        score,
                        y,
                    )
                )
    except Exception as exc:
        print("prosody fallback", i, repr(exc), flush=True)
        plan = []
        trials = []
    if trials:
        _, selected, y = max(trials, key=lambda t: t[0])
        method = "praat"
    else:
        y = x
        selected = dict(levels=[0, 0])
        method = "dry"
    y = y * min(0.92 / max(abs(y)), 0.093 / np.std(y))
    savewav(dest, y)
    review = bool(
        (lead and selected.get("actor", best["actor"]) < 0.30)
        or best.get("stress", {}).get("weak")
        or r.get("uncertain")
        or best["syllable_delta"] > 0.55
        or best["length"] > length * 1.35
        or best["sim"] < 0.2
        or (match["match"] and match["match"] != role)
    )
    write_json(
        meta,
        dict(
            id=i,
            voice=role,
            method=method,
            profile=profile["version"] if lead else "original",
            match=match,
            start=r["start"],
            end=r["end"],
            reference=text if scene else None,
            blocks=plan,
            review=review,
            takes=options,
            levels=selected["levels"],
            trials=[t[1] for t in trials],
        ),
    )
    print(
        time.ctime(),
        i,
        role,
        method,
        selected["levels"],
        best["ref"],
        round(time.monotonic() - start, 1),
        flush=True,
    )
    mx.clear_cache()


from performance_model import judge, original
from f0check import audit


def verify_performance(r):
    i = r["id"]
    role = r["voice"]
    meta = d / "metadata" / (i + ".json")
    m = json.loads(meta.read_text())
    if "pitch_check" in m:
        return
    dest = d / "parts" / role / (i + ".wav")
    x = original(r)
    y = read(dest)
    m["pitch_check"] = audit(x, y)
    if role != "short":
        m["review"] |= m["pitch_check"]["flag"]
        write_json(meta, m)
        return
    old = judge(r, x, y)
    m["performance_v1"] = old
    length = r["end"] - r["start"]
    safe = (
        length >= 1.8
        and not r.get("uncertain")
        and m["method"] != "approved"
        and old["pitch"]["reliable"]
    )
    trials = []
    folder = d / "takes" / i

    def test(z, key, plan, levels):
        if not np.isfinite(z).all() or np.std(z) < 0.002:
            return
        z = z * min(0.92 / max(abs(z)), 0.093 / np.std(z))
        q = judge(r, x, z)
        q.update(key=key, blocks=plan, levels=levels)
        q["eligible"] = bool(
            q["ok"]
            and q["similarity"] >= old.get("similarity", 0) - 0.03
            and q["quality"] > old["quality"] + 0.015
            and 0.76 < q["delivery"]["duration_ratio"] < 1.32
        )
        trials.append((q, z))

    if safe and i == "0005":
        test(
            read(p / "arc/edit2/parts/short/0005.wav")[: len(x)],
            "destino-2",
            [(0, 0.91, 0.12, 1.31), (0.95, 2.50, 1.46, 3.05), (2.50, 4.56, 3.06, 5.64)],
            [0.45, 0.40],
        )
    elif safe:

        def attempt(f):
            w = read(f)
            plan = blocks(w, x, True)
            if not all(
                b - a > 0.26 and 0.78 < (e - c) / (b - a) < 1.24 for a, b, c, e in plan
            ):
                return
            z = natural(w, x, plan, 0.62, 0.55)
            test(z, f.name, plan, [0.62, 0.55])

        for t in m["takes"]:
            if t["syllable_delta"] <= 0.5 and not t.get("stress", {}).get("weak"):
                attempt(folder / t["file"])
        text = italian(r)
        if (
            not old["ok"]
            and not any(q["eligible"] for q, z in trials)
            and m["match"]["match"] == "short"
            and 8 <= len(text) <= length * 26
            and len(text.split()) >= 2
        ):
            refpath = folder / "scene-it.wav"
            words = [
                (a, b)
                for a, b, _ in json.loads((p / "it.json").read_text())
                if r["start"] <= (a + b) / 2 < r["end"]
            ]
            start = max(0, min(r["start"], words[0][0]))
            end = max(r["end"], words[-1][1])
            raw, s = sf.read(
                p / "center.wav", start=round(start * 16000), stop=round(end * 16000)
            )
            sf.write(refpath, raw * 0.8 / max(abs(raw)), s)
            m["scene_text"] = text
            for seed in [357, 118]:
                if (d / "PAUSE").exists():
                    sys.exit()
                f = folder / f"scene-v1-{seed}.wav"
                if not f.exists():
                    mx.random.seed(seed)
                    limit = min(
                        224, max(58, int(length * 17 + 30), int(len(r["text"]) * 1.45))
                    )
                    chunks = list(
                        engine(profile["model"]).generate(
                            text=r["text"],
                            lang_code="Russian",
                            ref_audio=str(refpath),
                            ref_text=text,
                            temperature=0.64,
                            top_p=0.9,
                            max_tokens=limit,
                        )
                    )
                    if not chunks:
                        continue
                    w = np.concatenate(
                        [np.asarray(c.audio).reshape(-1) for c in chunks]
                    )
                    if (
                        not 0.55 * length
                        < len(w) / R
                        < min(limit * 0.079, 1.4 * length)
                        or not np.isfinite(w).all()
                        or np.std(w) < 0.004
                    ):
                        continue
                    savewav(f, w)
                if not (check(i, read(f)) or {}).get("weak"):
                    attempt(f)
                if any(q["eligible"] for q, z in trials):
                    break
    m["performance_trials"] = [q for q, z in trials]
    valid = [t for t in trials if t[0]["eligible"]]
    if valid:
        q, z = max(valid, key=lambda t: t[0]["quality"])
        if not (folder / "before-model.wav").exists():
            shutil.copyfile(dest, folder / "before-model.wav")
            shutil.copyfile(meta, folder / "before-model.json")
        savewav(dest, z)
        new = judge(r, x, read(dest))
        m.update(
            method="praat",
            levels=q["levels"],
            blocks=q["blocks"],
            performance_v1=new,
            previous_performance=old,
            selected_v1=q["key"],
            pitch_check=new["pitch"],
        )
        print(
            "performance",
            i,
            q["key"],
            old["pitch"].get("dub"),
            new["pitch"].get("dub"),
            flush=True,
        )
    m["review"] |= not m["performance_v1"]["ok"]
    write_json(meta, m)


import guided_episode as guided


def legacy(r):
    run(r)
    verify_performance(r)


def eligible(r):
    return r["voice"] == "short" and r["id"] not in ("0000", "0002")


def complete(r):
    f = d / "metadata" / (r["id"] + ".json")
    if not f.exists() or not (d / "parts" / r["voice"] / (r["id"] + ".wav")).exists():
        return False
    return "pitch_check" in json.loads(f.read_text()) and (
        not eligible(r) or guided.active(r)
    )


groups = guided.plan(rows)
assert [[r["id"] for r in g] for g in groups] == json.loads(
    (d / "v2/plan.json").read_text()
)
director = None
for g in groups:
    if (d / "PAUSE").exists():
        sys.exit()
    if all(complete(r) for r in g):
        continue
    try:
        if eligible(g[0]):
            if director is None:
                director = guided.Director(engine(profile["model"]))
            guided.process(g, director, legacy)
            mx.clear_cache()
        else:
            assert len(g) == 1
            legacy(g[0])
    except Exception:
        print("failed group", guided.key(g), flush=True)
        traceback.print_exc()
if all(complete(r) for r in rows):
    (d / "DONE").write_text(time.ctime())
