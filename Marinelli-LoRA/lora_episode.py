"""Isolated VoxCPM2 episode. Keep the identity reference and checkpoint fixed."""

import sys, os, fcntl, time, json, hashlib, shutil
from pathlib import Path

os.environ.update(
    HF_HUB_OFFLINE="1", TOKENIZERS_PARALLELISM="false", OPENBLAS_NUM_THREADS="1"
)
here = Path(__file__).resolve().parent
sys.path.insert(0, str(here.parent / "studio"))
os.environ.pop("PYTHONPATH", None)
from adapter import mx, attach, tree_flatten
import guided_episode as g
from mlx_audio.tts.utils import load_model
import numpy as np, soundfile as sf
from vox_trial import modeldir, scenes
from cast import write_json

p = g.p
d = p / "lora100"
d.mkdir(exist_ok=True)
ck = here / "local/steps/step-0100.safetensors"
anchor = Path(os.environ["MARINELLI_ANCHOR"])
rows = json.loads((p / "lines.json").read_text())
groups = [a for a in g.plan(rows) if a[0]["voice"] == "short"]
signature = {
    k: hashlib.sha256(f.read_bytes()).hexdigest()
    for k, f in [("adapter", ck), ("anchor", anchor), ("lines", p / "lines.json")]
}


def open_model():
    global model
    mx.set_cache_limit(350 * 1024**2)
    model = load_model(str(modeldir))
    net = attach(model, ck)
    state = mx.load(str(ck))
    assert all(
        mx.array_equal(a, state[k]).item()
        for k, a in tree_flatten(net.trainable_parameters())
    )
    assert any(
        mx.max(mx.abs(a)).item() > 0 for k, a in state.items() if k.endswith("lora_b")
    )
    print("verified", signature, len(groups), flush=True)


def generate(group, seed, scene=True):
    folder = d / "takes" / g.key(group)
    folder.mkdir(exist_ok=True, parents=True)
    text = " ".join(r["text"] for r in group)
    start = group[0]["start"]
    end = group[-1]["end"]
    kw = {"ref_audio": str(anchor)}
    special = {"0003-0005": "speech", "0022-0024": "answer"}.get(g.key(group))
    if scene and special in scenes:
        ref, _, it, _ = scenes[special]
        kw.update(prompt_audio=str(ref), prompt_text=it + " ")
    elif scene:
        words = [(a, b, w) for a, b, w in g.words if start <= (a + b) / 2 < end]
        it = "".join(w for _, _, w in words).strip()
        if (
            len(it) > 5
            and end - start >= 1.55
            and not any(r.get("uncertain") for r in group)
        ):
            ref = folder / "it.wav"
            if not ref.exists():
                x, s = g.sf.read(
                    p / "center.wav",
                    start=round(start * 16000),
                    stop=round(end * 16000),
                )
                if np.std(x) > 0.002:
                    sf.write(ref, x, s)
            if ref.exists():
                kw.update(prompt_audio=str(ref), prompt_text=it + " ")
    f = folder / f"{seed}-{int(scene)}.wav"
    cfg = dict(seed=seed, text=text, conditioning=kw, signature=signature)
    if f.exists():
        assert json.loads(f.with_suffix(".json").read_text()) == cfg
        return f
    mx.random.seed(seed)
    result = list(
        model.generate(
            text=text,
            **kw,
            max_tokens=min(195, max(45, round((end - start) * 9 + 14))),
            inference_timesteps=10,
            cfg_value=2.0,
        )
    )
    y = np.concatenate([np.asarray(c.audio).reshape(-1) for c in result])
    mx.clear_cache()
    if not np.isfinite(y).all() or np.std(y) < 0.0005:
        return None
    write_json(f.with_suffix(".json"), cfg)
    tmp = f.with_suffix(".tmp.wav")
    sf.write(
        tmp, y / max(1, np.max(abs(y)) / 0.97), result[0].sample_rate, subtype="PCM_24"
    )
    tmp.replace(f)
    print(
        time.ctime(),
        g.key(group),
        seed,
        round(len(y) / result[0].sample_rate, 2),
        flush=True,
    )
    return f


def single(r, y, hyp):
    z = y.copy()
    active = np.flatnonzero(abs(z) > 0.035 * max(abs(z)))
    if not len(active):
        return
    z = z[max(0, active[0] - 1440) : active[-1] + 2160]
    length = round(r["end"] * g.R) - round(r["start"] * g.R)
    speed = len(z) / length
    if speed > 1.8 or len(z) < 0.15 * g.R:
        return
    return [
        (
            z,
            dict(
                asr=hyp["text"],
                agreement=g.score(r["text"], hyp["text"]),
                speed=max(1, speed),
            ),
        )
    ]


def done(r):
    i = r["id"]
    return (d / "metadata" / f"{i}.json").exists() and (
        d / "parts/short" / f"{i}.wav"
    ).exists()


def process(group):
    if all(done(r) for r in group):
        return
    if (d / "PAUSE").exists():
        raise SystemExit
    text = " ".join(r["text"] for r in group)
    candidates = []
    multiple = len(group) > 1
    for seed, scene in [
        (357, True),
        (118, True),
        (357, False),
        (911, False),
        (975, True),
        (118, False),
        (701, False),
        (509, True),
    ][: 2 if multiple else 8]:
        if seed in (701, 509) or (seed == 118 and not scene):
            if candidates:
                break
        f = generate(group, seed, scene)
        if not f:
            continue
        hyp = g.transcribe(f)
        y = g.read24(f)
        agreement = g.score(text, hyp["text"])
        parts = g.divide(group, y, hyp)
        if not parts and not multiple:
            parts = single(group[0], y, hyp)
        if not parts:
            continue
        v, hz, *_ = g.features(y, g.R)
        ident = float(np.median(bank @ v))
        consistency = float(center @ v)
        speed = max(a["speed"] for _, a in parts)
        agreement = min(agreement, min(a["agreement"] for _, a in parts))
        # Digit normalization by ASR can make a correctly spoken date score poorly.
        from difflib import SequenceMatcher
        import re

        strict = lambda s: re.sub("[^а-яёa-z0-9]", "", s.lower())
        strict_score = SequenceMatcher(
            None, strict(text), strict(hyp["text"]), autojunk=False
        ).ratio()
        rank = (
            1.8 * agreement
            + 0.6 * strict_score
            + 0.8 * ident
            + 0.45 * consistency
            - 0.45 * (speed - 1)
            - 0.2 * (hz > 235)
        )
        stats = dict(
            seed=seed,
            identity=ident,
            consistency=consistency,
            hz=hz,
            strict=strict_score,
            rank=rank,
        )
        candidates.append((rank, f, parts, stats))
        if (
            agreement >= 0.98
            and strict_score >= 0.98
            and ident >= 0.36
            and consistency >= 0.4
            and speed <= 1.19
            and hz < 235
        ):
            break
    if multiple and (
        not candidates or max(candidates, key=lambda x: x[0])[3]["strict"] < 0.91
    ):
        mid = len(group) // 2
        process(group[:mid])
        process(group[mid:])
        return
    if not candidates:
        raise ValueError("no renderable take " + g.key(group))
    _, f, parts, stats = max(candidates, key=lambda x: x[0])
    for r, (z, a) in zip(group, parts):
        i = r["id"]
        meta = dict(
            id=i,
            voice="short",
            profile="VoxCPM2-LoRA-100",
            method="monologue" if multiple else "single",
            group=g.key(group),
            source=str(f),
            start=r["start"],
            end=r["end"],
            signature=signature,
            **stats,
            **a,
        )
        meta["review"] = bool(
            stats["strict"] < 0.94
            or stats["identity"] < 0.28
            or a["speed"] > 1.23
            or stats["hz"] > 230
        )
        g.wav(d / "parts/short" / f"{i}.wav", z)
        write_json(d / "metadata" / f"{i}.json", meta)
    print(
        time.ctime(),
        "ready",
        g.key(group),
        stats["seed"],
        round(stats["identity"], 3),
        flush=True,
    )


def main():
    global bank, center
    lock = (d / "lock").open("a")
    fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    if (d / "RENDERED").exists() or (d / "PAUSE").exists():
        return
    (d / "metadata").mkdir(exist_ok=True)
    (d / "parts/short").mkdir(parents=True, exist_ok=True)
    if (d / "signature.json").exists():
        assert json.loads((d / "signature.json").read_text()) == signature
    else:
        write_json(d / "signature.json", signature)
    bank = np.load(p / "monologue-22/guided/validation.npy")
    center = g.features(*sf.read(anchor))[0]
    if not all(done(r) for r in rows if r["voice"] == "short"):
        open_model()
        import traceback

        for group in groups:
            try:
                process(group)
            except Exception:
                traceback.print_exc()
                print("failed", g.key(group), flush=True)
            count = sum(done(r) for r in rows if r["voice"] == "short")
            write_json(
                d / "progress.json",
                dict(
                    ready=count,
                    total=sum(r["voice"] == "short" for r in rows),
                    updated=time.ctime(),
                ),
            )
    assert all(done(r) for r in rows if r["voice"] == "short")
    from render100 import finish

    finish(p, d, rows, signature)


if __name__ == "__main__":
    main()
