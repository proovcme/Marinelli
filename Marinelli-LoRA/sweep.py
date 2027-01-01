"""Render both independent scenes with intermediate acoustic adapters."""

import sys, os, json
from pathlib import Path
import vox_trial as trial
from adapter import attach, mx, tree_flatten
from mlx_audio.tts.utils import load_model

os.environ.pop("PYTHONPATH", None)
run = Path("local", sys.argv[1]).resolve()
original = trial.work
mx.set_cache_limit(350 * 1024**2)
trial.mx = mx
trial.m = load_model(str(trial.modeldir))
net = attach(trial.m)
for step in map(int, sys.argv[2:]):
    state = mx.load(str(run / f"step-{step:04d}.safetensors"))
    net.load_weights(list(state.items()), strict=False)
    assert all(
        mx.array_equal(a, state[k]).item()
        for k, a in tree_flatten(net.trainable_parameters())
    )
    trial.work = run / str(step)
    trial.work.mkdir()
    print("Step", step, flush=True)
    for name in ("answer", "speech"):
        trial.run(name, "guided", 357)
        a, b = [
            json.loads((d / name / "guided-357.settings.json").read_text())
            for d in (original, trial.work)
        ]
        assert all(a[k] == b[k] for k in ("seed", "text", "conditioning", "mode", "sr"))
