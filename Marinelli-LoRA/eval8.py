from e08 import inputs, work, seeds, json
import os
import vox_trial as t
from adapter import attach, mx, tree_flatten
from mlx_audio.tts.utils import load_model

os.environ.pop("PYTHONPATH", None)
scenes = dict(inputs())
for name, (ref, *_) in scenes.items():
    donor = next(iter(t.select(ref)))
    print(name, donor, flush=True)
    assert not donor.startswith("e8-")
mx.set_cache_limit(350 * 1024**2)
t.mx = mx
t.m = load_model(str(t.modeldir))
net = attach(t.m)
assert all(
    mx.max(mx.abs(v)).item() == 0
    for b, v in tree_flatten(net.trainable_parameters())
    if b.endswith("lora_b")
)
states = {0: dict(tree_flatten(net.trainable_parameters()))}
for k in (40, 100):
    states[k] = mx.load(f"local/steps/step-{k:04d}.safetensors")
for seed in seeds:
    for name, scene in scenes.items():
        t.scenes["answer"] = scene
        baseline = None
        for k, state in states.items():
            net.load_weights(list(state.items()), strict=False)
            assert all(
                mx.array_equal(a, state[b]).item()
                for b, a in tree_flatten(net.trainable_parameters())
            )
            t.work = work / name / str(k)
            t.work.mkdir(parents=True, exist_ok=True)
            print(name, seed, k, flush=True)
            t.run("answer", "guided", seed)
            settings = json.loads(
                (t.work / "answer" / f"guided-{seed}.settings.json").read_text()
            )
            assert (
                settings["text"] == scene[3]
                and settings["conditioning"]["prompt_text"].strip() == scene[2]
            )
            signature = [
                settings[x] for x in ("seed", "text", "conditioning", "mode", "sr")
            ]
            if baseline is None:
                baseline = signature
            assert signature == baseline
