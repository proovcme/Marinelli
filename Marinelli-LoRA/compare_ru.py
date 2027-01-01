"""Generate and loudness-match held-out Russian trials without touching production."""

import os, sys, json
from pathlib import Path
import numpy as np
import soundfile as sf
from adapter import attach, mx, tree_flatten
from mlx_audio.tts.utils import load_model
import vox_trial as trial

os.environ.pop("PYTHONPATH", None)
run = Path("local", sys.argv[1]).resolve()
checkpoint = run / "best.safetensors"
original = trial.work
trial.work = run / "test"
trial.work.mkdir()
dest = Path("../studio/compare/LoRA", run.name).resolve()
dest.mkdir(parents=True, exist_ok=True)
os.chdir(dest.parents[2])
from vox_compare import clip, sr

mx.set_cache_limit(350 * 1024**2)
trial.mx = mx
trial.m = load_model(str(trial.modeldir))
net = attach(trial.m, checkpoint)
state = mx.load(str(checkpoint))
assert all(
    mx.array_equal(a, state[k]).item()
    for k, a in tree_flatten(net.trainable_parameters())
)
assert any(
    mx.max(mx.abs(v)).item() > 0 for k, v in state.items() if k.endswith("lora_b")
)
for name in ["answer", "quiet", "speech"]:
    trial.run(name, "guided", 357)
    files = [p / name / "guided-357.wav" for p in (original, trial.work)]
    a, b = [json.loads(f.with_suffix(".settings.json").read_text()) for f in files]
    assert all(a[k] == b[k] for k in ("seed", "text", "conditioning", "mode", "sr"))
    assert files[0].read_bytes() != files[1].read_bytes()
    clips = [clip(f) for f in [trial.scenes[name][0], *files]]
    g = min(1.0, 0.96 / max(max(abs(x)) for x in clips))
    sf.write(
        dest / (name + ".wav"),
        np.concatenate([np.r_[x * g, np.zeros(sr // 2)] for x in clips]),
        sr,
        subtype="PCM_24",
    )
