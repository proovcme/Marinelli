import os

"""Episode 1. Condition synthesis on the scene plus the season voice bank."""
from envelope import extract, error, out, src
from voice_match import *
from cast import write_json
import json, time, os

d = p / "studio"
v = d / "v2"
v.mkdir(exist_ok=True)
R = 24000
words = json.loads((p / "it.json").read_text())


def plan(rows):
    groups = []
    for r in rows:
        g = groups[-1] if groups else []
        key = r["id"]
        merge = (
            g
            and r["voice"] == "short"
            and g[-1]["voice"] == "short"
            and not r.get("uncertain")
            and not g[-1].get("uncertain")
            and key not in ("0002", "0003", "0022")
            and g[-1]["id"] not in ("0000", "0002", "0005", "0024")
            and len(g) < 4
            and r["start"] - g[-1]["end"] < 1.6
            and r["end"] - g[0]["start"] < 16.8
            and sum(len(t["text"]) for t in g) + len(r["text"]) < 216
        )
        if merge:
            g.append(r)
        else:
            groups.append([r])
    assert [r for g in groups for r in g] == rows
    return groups


def key(g):
    return g[0]["id"] + "-" + g[-1]["id"]


def build():
    w = np.load(out / "weights.npy")
    anchors = np.stack(
        [
            np.load(src.parent / (n + ".npy"))
            for n in ("opening", "short", "decl", "soft")
        ]
    )
    rows = []
    for ep in range(1, 7):
        for row in json.loads((src / f"e{ep}.json").read_text()):
            if ep == 1 and row["start"] < 160:
                continue
            f = src / row["file"]
            a, b = extract(f)
            if len(a) < 115:
                continue
            sim = float(np.mean(anchors @ features(*sf.read(f))[0]))
            rows.append(
                [
                    f.name,
                    sim - 0.02 * error(a, b, w),
                    np.percentile(a[:, 1], [15, 50, 85]).tolist(),
                    np.median(b, axis=0).tolist(),
                ]
            )
    write_json(v / "bank.json", rows)


@lru_cache(None)
def profiles():
    return json.loads((v / "bank.json").read_text())


def select(ref):
    w = np.load(out / "weights.npy")
    x, y = extract(ref)
    if len(x) < 15:
        x, y = extract(src.parent / "opening.wav")
    target = np.median(x @ w, axis=0)
    pitch = np.percentile(x[:, 1], [15, 50, 85])
    ranks = sorted(
        [
            (
                a - 0.42 * np.mean(abs(pitch - b)) - 0.032 * np.mean(abs(target - c)),
                name,
            )
            for name, a, b, c in profiles()
        ],
        reverse=True,
    )[:10]
    weights = np.exp(20 * np.array([r[0] for r in ranks]))
    weights /= weights.sum()
    return dict(zip([r[1] for r in ranks], weights.tolist()))


if __name__ == "__main__":
    gs = plan(json.loads((p / "lines.json").read_text()))
    print(
        len(gs),
        len([g for g in gs if len(g) > 1]),
        sum(len(g) for g in gs if len(g) > 1),
        [key(g) for g in gs[:15]],
        flush=True,
    )
    write_json(v / "plan.json", [[r["id"] for r in g] for g in gs])
    build()


def wav(f, x):
    tmp = f.with_suffix(".tmp.wav")
    sf.write(tmp, x, R, subtype="PCM_16")
    tmp.replace(f)


def read24(f):
    x, s = sf.read(f)
    return resample_poly(x, R, s) if s != R else x


def unit(x):
    return x / max(1e-8, np.linalg.norm(x))


class Director:
    def __init__(self, m):
        self.m = m
        self.encoder = m.extract_speaker_embedding

    @lru_cache(144)
    def emb(self, f):
        from mlx_audio.utils import load_audio
        import mlx.core as mx

        return np.array(
            self.encoder(load_audio(str(f), sample_rate=R)).astype(mx.float32)
        )

    def generate(self, g, count=3, warm=False):
        import mlx.core as mx

        folder = v / key(g)
        folder.mkdir(exist_ok=True)
        start = g[0]["start"]
        end = g[-1]["end"]
        span = end - start
        text = " ".join(r["text"].strip() for r in g)
        use = [(l, h, w) for l, h, w in words if start <= (l + h) / 2 < end]
        reftext = "".join(w for _, _, w in use).strip()
        valid = bool(
            use
            and span >= 1.55
            and 6 <= len(reftext) <= span * 26
            and use[0][0] >= start - 0.52
            and use[-1][1] <= end + 0.52
            and not any(r.get("uncertain") for r in g)
        )
        l = min(start, use[0][0]) if valid else start
        h = max(end, use[-1][1]) if valid else end
        scene = folder / "scene.wav"
        x, s = sf.read(p / "center.wav", start=round(l * 16000), stop=round(h * 16000))
        if not scene.exists():
            sf.write(scene, 0.81 * x / max(1e-5, max(abs(x))), s)
        ref = scene
        if not valid or np.std(x) < 0.001:
            ref = src.parent / "opening.wav"
            reftext = ref.with_suffix(".txt").read_text()
        donors = select(scene)
        blend = unit(sum(t * unit(self.emb(src / n)) for n, t in donors.items()))
        scenevec = self.emb(ref)
        intro = unit(self.emb(p / "season-vc/performance.wav"))
        m = self.m
        for seed, a, b in [
            (357, 0.23, 0.10),
            (118, 0.40, 0.22),
            (975, 0.15, 0.37),
            (57, 0.31, 0.05),
            (509, 0.5, 0.21),
        ][:count]:
            f = folder / f"{seed}.wav"
            if not warm and (d / "PAUSE").exists():
                raise SystemExit
            if not f.exists():
                voice = mx.array(
                    unit((1 - a - b) * unit(scenevec) + a * blend + b * intro)
                    * np.linalg.norm(scenevec)
                )
                calls = []

                def inject(self, audio):
                    calls.append(True)
                    return voice

                old = type(m).extract_speaker_embedding
                limit = min(365, max(65, int(span * 18 + 26), int(len(text) * 1.5)))
                try:
                    type(m).extract_speaker_embedding = inject
                    mx.random.seed(seed)
                    chunks = list(
                        m.generate(
                            text=text,
                            lang_code="Russian",
                            ref_audio=str(ref),
                            ref_text=reftext,
                            temperature=0.71,
                            top_p=0.91,
                            max_tokens=limit,
                        )
                    )
                finally:
                    type(m).extract_speaker_embedding = old
                if len(calls) != 1:
                    raise RuntimeError("missing voice control")
                if not chunks or chunks[0].sample_rate != R:
                    continue
                y = np.concatenate([np.asarray(c.audio).flatten() for c in chunks])
                if (
                    not np.isfinite(y).all()
                    or len(y) / R >= limit * 0.079
                    or np.std(y) < 0.003
                ):
                    continue
                write_json(
                    f.with_suffix(".json"),
                    dict(
                        text=text,
                        italian=reftext,
                        ref=str(ref),
                        seed=seed,
                        bank=donors,
                        weights=[1 - a - b, a, b],
                        controlled=True,
                    ),
                )
                wav(f, y)
                print(
                    time.ctime(),
                    "guided",
                    key(g),
                    seed,
                    round(len(y) / R, 2),
                    flush=True,
                )
            yield f


import subprocess, sys, re, difflib
from performance_model import judge, original
from stress_check import check
from marinelli import delivery
from mix import ff
from scipy.ndimage import uniform_filter1d

asr = None


def transcribe(f):
    global asr
    cache = f.with_suffix(".asr.json")
    if cache.exists() and cache.stat().st_mtime >= f.stat().st_mtime:
        return json.loads(cache.read_text())
    if asr is None or asr.poll() is not None:
        python = Path(os.environ["MARINELLI_ASR_PYTHON"])
        asr = subprocess.Popen(
            [str(python), str(Path(__file__).with_name("episode_asr.py"))],
            text=True,
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
        )
    print(f, file=asr.stdin, flush=True)
    a = json.loads(asr.stdout.readline())
    if "error" in a:
        raise RuntimeError(a["error"])
    write_json(cache, a)
    return a


def clean(t):
    return re.sub(
        "[^а-яa-z0-9]",
        "",
        t.lower()
        .replace("ё", "е")
        .replace("20 ", "двадцать ")
        .replace("20лет", "двадцатьлет"),
    )


def score(a, b):
    return difflib.SequenceMatcher(None, clean(a), clean(b), autojunk=False).ratio()


def divide(g, y, result):
    # Find a monotone allocation of recognized words, then cut only in a local energy minimum.
    words = result["words"]
    if len(words) < len(g):
        return

    @lru_cache(None)
    def path(i, k):
        if i == len(g):
            return (0, []) if k == len(words) else (-1000, [])
        best = (-1000, [])
        for j in range(k + 1, len(words) - (len(g) - i) + 2):
            if i == len(g) - 1 and j != len(words):
                continue
            text = " ".join(t[0] for t in words[k:j])
            ratio = score(g[i]["text"], text)
            if ratio < 0.74:
                continue
            val, follow = path(i + 1, j)
            if ratio + val > best[0]:
                best = (ratio + val, [(j, ratio, text)] + follow)
        return best

    _, matches = path(0, 0)
    if len(matches) != len(g):
        return
    power = uniform_filter1d(y * y, round(0.024 * R)).clip(min=0)
    cuts = [0]
    for j, _, _ in matches[:-1]:
        mid = 0.5 * (words[j - 1][2] + words[j][1])
        l = max(cuts[-1] + int(0.14 * R), int((mid - 0.13) * R))
        h = min(len(y) - int(0.14 * R), int((mid + 0.13) * R))
        if h <= l:
            return
        idx = l + np.argmin(
            power[l:h]
            + 0.015 * power.mean() * ((np.arange(l, h) / R - mid) / 0.13) ** 2
        )
        if power[idx] > 0.15 * power.mean():
            return
        cuts.append(int(idx))
    cuts.append(len(y))
    parts = []
    for r, l, h, (_, ratio, text) in zip(g, cuts, cuts[1:], matches):
        z = y[l:h].copy()
        if len(z) < 0.18 * R:
            return
        # Only discard quiet margins, never clip a word at the subtitle boundary.
        active = np.flatnonzero(power[l:h] > max(1e-6, power[l:h].max() * 0.001))
        if len(active) < 0.07 * R:
            return
        z = z[max(0, active[0] - 1920) : active[-1] + 2880]
        size = round(r["end"] * R) - round(r["start"] * R)
        speed = len(z) / size
        if speed > 1.30 or len(z) / R < 0.026 * len(clean(r["text"])):
            return
        if speed > 1:
            z = np.frombuffer(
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
                    f"atempo={speed * 1.012}",
                    "-f",
                    "f32le",
                    "-",
                    raw=z.astype("<f4").tobytes(),
                ),
                "<f4",
            ).astype(float)
        if len(z) > size + 240 or len(z) < 0.17 * R or np.std(z) < 0.002:
            return
        z = z[:size]
        z[:160] *= np.linspace(0, 1, 160)
        z[-160:] *= np.linspace(1, 0, 160)
        z *= min(0.93 / max(abs(z)), 0.09 / np.std(z))
        parts.append(
            (
                z,
                dict(
                    asr=text,
                    agreement=round(ratio, 4),
                    cut=[l, h],
                    speed=round(max(1, speed), 3),
                ),
            )
        )
    return parts


def choose(g, director):
    ref = original(dict(start=g[0]["start"], end=g[-1]["end"]))
    folder = v / key(g)
    trials = []
    options = []
    for f in director.generate(g, 3 if len(g) > 1 else 5):
        result = transcribe(f)
        agreement = score(" ".join(t["text"] for t in g), result["text"])
        t = dict(file=f.name, asr=result["text"], agreement=round(agreement, 4))
        trials.append(t)
        if agreement < 0.85:
            continue
        y = read24(f)
        parts = divide(g, y, result)
        if not parts:
            continue
        a, b = extract(f)
        if len(a) < 5:
            continue
        loss = error(a, b, np.load(out / "weights.npy"))
        sim = compare(features(ref, R), features(y, R))
        penalty = delivery(ref, y)["penalty"]
        rank = (
            sim["score"]
            - 0.045 * loss
            - penalty
            - 1.6 * (1 - agreement)
            - 0.3 * max(info["speed"] - 1 for z, info in parts)
        )
        t.update(rank=round(rank, 4), envelope=round(loss, 3), sim=sim["sim"])
        options.append((rank, f, parts))
        if len(trials) >= 3 and len(options) >= 2:
            break
    write_json(folder / "scores.json", trials)
    if not options:
        return None
    _, f, parts = max(options, key=lambda k: k[0])
    return parts, f, trials


def commit(g, parts, f, trials, method):
    group = key(g)
    ready = []
    for r, (z, extra) in zip(g, parts):
        i = r["id"]
        quality = judge(r, original(r), z)
        stress = check(i, z) or {}
        review = bool(
            r.get("uncertain")
            or not quality["ok"]
            or stress.get("weak")
            or extra.get("agreement", 1) < 0.97
            or extra.get("speed", 1) > 1.16
        )
        meta = dict(
            id=i,
            voice="short",
            start=r["start"],
            end=r["end"],
            profile="guided-v2",
            method=method,
            group=group,
            group_ids=[a["id"] for a in g],
            source=str(f),
            takes=trials,
            review=review,
            pitch_check=quality["pitch"],
            performance_v1=quality,
            stress=stress,
            **extra,
        )
        ready.append((i, z, meta))
    for i, z, meta in ready:
        wav(d / "parts/short" / (i + ".wav"), z)
        write_json(d / "metadata" / (i + ".json"), meta)
    print(time.ctime(), "committed", group, method, f.name, flush=True)


def active(r):
    meta = d / "metadata" / (r["id"] + ".json")
    if not meta.exists() or not (d / "parts/short" / (r["id"] + ".wav")).exists():
        return False
    return json.loads(meta.read_text()).get("profile") == "guided-v2"


def process(g, director, legacy):
    if (d / "PAUSE").exists():
        raise SystemExit
    if all(active(r) for r in g):
        return
    if key(g) == "0003-0005":
        f = p / "season-vc/final.wav"
        y = read24(f)
        parts = []
        for r in g:
            l = round((r["start"] - 46.8) * R)
            h = round((r["end"] - 46.8) * R)
            parts.append((y[l:h], dict(cut=[l, h])))
        commit(
            g,
            parts,
            f,
            [dict(file="continuous-357.wav", seed=357)],
            "selected-monologue",
        )
        return
    flag = v / key(g) / "split"
    found = None if flag.exists() else choose(g, director)
    if found:
        commit(g, *found, "monologue" if len(g) > 1 else "guided-single")
    elif len(g) > 1:
        flag.touch()
        mid = len(g) // 2
        for sub in (g[:mid], g[mid:]):
            process(sub, director, legacy)
    else:
        r = g[0]
        legacy(r)
        meta = d / "metadata" / (r["id"] + ".json")
        prev = json.loads(meta.read_text())
        f = d / "parts/short" / (r["id"] + ".wav")
        hypothesis = transcribe(f)
        agreement = score(r["text"], hypothesis["text"])
        prev.update(
            profile="guided-v2",
            group=key(g),
            group_ids=[r["id"]],
            fallback=True,
            review=True,
            asr=hypothesis["text"],
            agreement=round(agreement, 4),
        )
        write_json(meta, prev)
        print("review fallback", key(g), agreement, flush=True)
