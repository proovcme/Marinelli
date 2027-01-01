"""Local script variants, supplied outside Git. Keep the episode queue untouched."""

from e08 import inputs, work
from adapter import attach, mx, tree_flatten
from mlx_audio.tts.utils import load_model
import vox_trial as t
import json, os

os.environ.pop("PYTHONPATH", None)
scenes = dict(inputs())
mx.set_cache_limit(350 * 1024**2)
t.mx = mx
t.m = load_model(str(t.modeldir))
net = attach(t.m)
for name, step, seed in [("danger", 100, 357), ("air", 40, 357)]:
    state = mx.load(f"local/steps/step-{step:04d}.safetensors")
    net.load_weights(list(state.items()), strict=False)
    assert all(
        mx.array_equal(a, state[k]).item()
        for k, a in tree_flatten(net.trainable_parameters())
    )
    ref, _, it, orig = scenes[name]
    files = [ref, work / name / str(step) / "answer" / f"guided-{seed}.wav"]
    for i, text in enumerate(json.loads((work / "variants.json").read_text())[name]):
        t.work = work / "adapt" / name / str(i)
        t.work.mkdir(parents=True, exist_ok=True)
        t.scenes["answer"] = (ref, None, it, text)
        t.run("answer", "guided", seed)
        f = t.work / "answer" / f"guided-{seed}.wav"
        a, b = [
            json.loads(x.with_suffix(".settings.json").read_text())
            for x in (files[1], f)
        ]
        assert (
            all(a[k] == b[k] for k in ("conditioning", "seed", "mode", "sr"))
            and b["text"] == text
        )
        files.append(f)
    from pathlib import Path

    dest = Path("../studio/compare/LoRA/E08").resolve()
    prev = Path.cwd()
    os.chdir(dest.parents[2])
    from vox_compare import clip, sr

    os.chdir(prev)
    clips = [clip(x) for x in files]
    g = min(1.0, 0.96 / max(max(abs(x)) for x in clips))
    t.sf.write(
        dest / f"{name}-adapted.wav",
        t.np.concatenate([t.np.r_[x * g, t.np.zeros(sr // 2)] for x in clips]),
        sr,
        subtype="PCM_24",
    )
