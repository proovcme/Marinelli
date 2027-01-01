"""Isolated VoxCPM2 trials. Never writes to episode tracks or the launchd queue."""

import os, sys, time, json

os.environ.update(
    HF_HUB_OFFLINE="1", OPENBLAS_NUM_THREADS="1", TOKENIZERS_PARALLELISM="false"
)
from guided_episode import (
    p,
    base,
    src,
    out,
    select,
    read24,
    extract,
    error,
    transcribe,
    score,
    write_json,
)
from voice_match import features, np, sf
from marinelli import delivery
from pathlib import Path

modeldir = base / "VoxCPM2-8bit"
work = p / "vox-trials"
work.mkdir(exist_ok=True)
q = p / "monologue-22"
manifest = p / "scenes.json"
scenes = {}
if manifest.exists():
    for name, row in json.loads(manifest.read_text()).items():
        scenes[name] = (p / row["audio"], None, row["it"], row["ru"])


def metrics(name, f):
    ref, old, it, ru = scenes[name]
    hyp = transcribe(f)
    x = read24(f)
    orig = read24(ref)
    a, b = extract(f)
    if not len(a):
        return dict(asr=hyp["text"], valid=False)
    w = np.load(out / "weights.npy")
    bank = np.load(q / "guided/validation.npy")
    vector, hz, _, _ = features(x, 24000)
    refvec, hz0, _, _ = features(orig, 24000)
    return dict(
        asr=hyp["text"],
        agreement=round(score(ru, hyp["text"]), 3),
        seconds=round(len(x) / 24000, 3),
        scene=round(float(vector @ refvec), 4),
        bank=round(float(np.median(bank @ vector)), 4),
        hz=round(hz, 1),
        original_hz=round(hz0, 1),
        envelope=round(error(a, b, w), 3),
        delivery=delivery(orig, x),
    )


def run(name, mode, seed=357):
    ref, old, it, ru = scenes[name]
    folder = work / name
    folder.mkdir(exist_ok=True)
    donors = select(ref)
    choice = src / list(donors)[0]
    if mode == "second":
        choice = src / list(donors)[1]
    if mode == "scene":
        choice = ref
    kw = dict(ref_audio=str(choice))
    if mode != "clone":
        kw.update(prompt_audio=str(ref), prompt_text=it + " ")
    f = folder / f"{mode}-{seed}.wav"
    if not f.exists():
        mx.random.seed(seed)
        start = time.monotonic()
        limit = {"quiet": 46, "answer": 90, "speech": 158}[name]
        result = list(
            m.generate(
                text=ru, **kw, max_tokens=limit, inference_timesteps=10, cfg_value=2.0
            )
        )
        y = np.concatenate([np.asarray(c.audio).reshape(-1) for c in result])
        assert np.isfinite(y).all() and np.std(y) > 0.0005
        write_json(
            f.with_suffix(".settings.json"),
            dict(
                seed=seed,
                mode=mode,
                text=ru,
                conditioning=kw,
                donors=donors,
                runtime=time.monotonic() - start,
                tokens=result[0].token_count,
                sr=result[0].sample_rate,
            ),
        )
        sf.write(
            f,
            y / max(1, np.max(abs(y)) / 0.97),
            result[0].sample_rate,
            subtype="PCM_24",
        )
        mx.clear_cache()
    stats = metrics(name, f)
    write_json(f.with_suffix(".json"), stats)
    print(name, f.stem, stats, flush=True)


if __name__ == "__main__":
    import mlx.core as mx
    from mlx_audio.tts.utils import load_model

    mx.set_cache_limit(300 * 1024**2)
    while not (modeldir / "model.safetensors").exists():
        time.sleep(2)
    m = load_model(str(modeldir))
    print("model loaded", m.sample_rate, flush=True)
    if sys.argv[1:]:
        for s in sys.argv[1:]:
            name, mode, seed = s.split("/")
            run(name, mode, int(seed))
    else:
        for mode in ["guided", "scene", "second"]:
            for name in scenes:
                run(name, mode)
