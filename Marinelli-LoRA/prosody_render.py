"""Inject learned controls before each acoustic sampling step in an isolated process."""

from contextlib import contextmanager
from prosody import Prosody, features, sha, attach, load_model, STEP, FIELDS
from pathlib import Path
import numpy as np, soundfile as sf, mlx.core as mx
import argparse, json, os


def residual(cfg, run, x, s):
    info = json.loads((run / "training.json").read_text())
    weights = run / "best.safetensors"
    if (
        ("anchor" in info and info["anchor"] != sha(cfg["anchor"]))
        or cfg["id"] != info["role"]
        or info["identity"] != sha(cfg["identity"])
        or info["fields"] != FIELDS
        or sha(weights) != info["sha"]
        or not info["step"]
    ):
        raise ValueError("Role, identity, feature order or trained weights mismatch")
    p = Prosody(2048)
    p.load_weights(str(weights))
    a = (features(x, s) - np.array(info["mean"])) / np.array(info["std"])
    return p(mx.array(a.clip(-3, 3), dtype=mx.float32))


@contextmanager
def guided(model, delta, gain, begin=0):
    decoder = model.feat_decoder
    cls = type(decoder)
    old = cls.sample
    step = 0

    def sample(self, **kw):
        nonlocal step
        if self is decoder:
            if begin <= step < len(delta):
                kw["mu"] = kw["mu"] + (gain * delta[step]).astype(kw["mu"].dtype)
            step += 1
        return old(self, **kw)

    cls.sample = sample
    try:
        yield
    finally:
        cls.sample = old


if __name__ == "__main__":
    os.umask(0o077)
    ap = argparse.ArgumentParser()
    for k in ["profile", "run", "guide", "out"]:
        ap.add_argument(k, type=Path)
    ap.add_argument("--original", required=True)
    ap.add_argument("--text", required=True)
    ap.add_argument("--gain", type=float, default=0.4)
    ap.add_argument("--seed", type=int, default=642)
    args = ap.parse_args()
    cfg = json.loads(args.profile.read_text())
    if args.out.exists():
        raise FileExistsError(args.out)
    delta = residual(cfg, args.run, *sf.read(args.guide))
    model = load_model(cfg["model"])
    attach(model, Path(cfg["identity"])).freeze()
    mx.random.seed(args.seed)
    with guided(model, delta, args.gain):
        parts = list(
            model.generate(
                text=args.text,
                ref_audio=cfg["anchor"],
                prompt_audio=str(args.guide),
                prompt_text=args.original.strip() + " ",
                max_tokens=len(delta) * 2 + 16,
                inference_timesteps=10,
                cfg_value=2.0,
            )
        )
    assert len(parts) == 1
    sf.write(
        args.out,
        np.asarray(parts[0].audio).flatten(),
        parts[0].sample_rate,
        subtype="FLOAT",
    )
