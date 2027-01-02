"""Role-specific residual conditioning of frozen VoxCPM2. No waveform transforms."""

import argparse, json, hashlib, os
from pathlib import Path
import numpy as np
import soundfile as sf
import parselmouth as pm
import mlx.core as mx
import mlx.nn as nn
import mlx.optimizers as optim
from mlx.utils import tree_flatten
from mlx_audio.tts.utils import load_model
from adapter import attach

STEP = 0.16
FIELDS = [
    "pitch",
    "voicing",
    "level",
    "quiet",
    "rise",
    "attack",
    "local_activity",
    "pulse_rate",
]


def sha(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def features(x, s, n=None):
    if x.ndim == 2:
        x = x.mean(axis=1)
    n = n or int(np.ceil(len(x) / (s * STEP)))
    t = np.arange(n * 16) * 0.01 + 0.005
    pitch = pm.Sound(x, sampling_frequency=s).to_pitch(
        time_step=0.01, pitch_floor=70, pitch_ceiling=350
    )
    f = np.interp(t, pitch.xs(), pitch.selected_array["frequency"], left=0, right=0)
    size = round(s * 0.01)
    frames = np.pad(x, (0, max(0, len(t) * size - len(x))))[: len(t) * size].reshape(
        -1, size
    )
    db = 10 * np.log10(1e-10 + (frames**2).mean(1))
    db -= np.percentile(db, 90)
    voiced = (f >= 70) & (db > -24)
    f = np.where(voiced, 12 * np.log2(np.maximum(70, f) / 140), 0.0)

    def avg(v):
        return v.reshape(n, 16).mean(1)

    v = avg(voiced)
    h = avg(f) / np.maximum(0.05, v)
    level = avg(np.maximum(-40, db))
    active = avg(db > -18)
    smooth = lambda a: np.convolve(
        np.pad(a, (2, 2), mode="edge"), np.ones(5) / 5, "valid"
    )
    pulses = avg((db > -12) & (np.roll(db, 1) <= -12)) * 16
    return np.stack(
        [
            h,
            v,
            level,
            avg(db < -24),
            np.diff(h, prepend=h[0]) * v * np.roll(v, 1),
            np.diff(level, prepend=level[0]),
            smooth(active),
            smooth(pulses),
        ],
        1,
    ).astype("f")


class Prosody(nn.Module):
    def __init__(self, width):
        super().__init__()
        self.down = nn.Linear(len(FIELDS), 32, bias=False)
        self.up = nn.Linear(32, width, bias=False)
        self.up.weight = mx.zeros_like(self.up.weight)

    def __call__(self, x):
        return self.up(nn.tanh(self.down(x)))


def dataset(cfg):
    data = {"train": [], "val": []}
    seen = set()
    episodes = set()
    held = set()
    seen.add(sha(cfg["anchor"]))
    for r in json.loads(Path(cfg["manifest"]).read_text()):
        split = r["split"]
        name = Path(r["file"])
        if name.is_absolute() or ".." in name.parts:
            raise ValueError(name)
        src = Path(cfg["bank"]) / name
        key = sha(src)
        if key in seen:
            raise ValueError("duplicate audio")
        seen.add(key)
        (episodes if split == "train" else held).add(r["episode"])
        with np.load(Path(cfg["cache"]) / name.with_suffix(".npz")) as z:
            if not cfg.get("legacy_cache", False) and (
                str(z.get("source", "")) != key or str(z.get("role", "")) != cfg["id"]
            ):
                raise ValueError("Wrong cache for " + str(name))
            if str(z["text"]) != r["text"]:
                raise ValueError(name)
            y = z["y"]
            mu = z["mu"]
            x, s = sf.read(src)
            if abs(len(x) / s - len(y) * STEP) > 0.17:
                raise ValueError(name)
            data[split].append(
                (
                    mu,
                    y,
                    np.concatenate([np.zeros_like(y[:1]), y[:-1]]),
                    features(x, s, len(y)),
                )
            )
    if not episodes or not held or episodes & held:
        raise ValueError("split by episode")
    print({k: len(v) for k, v in data.items()}, flush=True)
    return [tuple(np.concatenate(c) for c in zip(*rows)) for rows in data.values()]


def train(cfg, out, steps):
    from role_profile import validate

    validate(cfg)
    mx.random.seed(318)
    mx.set_cache_limit(350 * 1024**2)
    trainset, val = dataset(cfg)
    mean = trainset[-1].mean(0)
    std = trainset[-1].std(0).clip(0.01)
    for data in [trainset, val]:
        data[-1][:] = np.clip((data[-1] - mean) / std, -3, 3)
    model = load_model(cfg["model"])
    net = attach(model, Path(cfg["identity"]))
    net.freeze()
    assert not tree_flatten(net.trainable_parameters())
    p = Prosody(trainset[0].shape[1])
    opt = optim.AdamW(learning_rate=0.003, weight_decay=0.01)

    def batch(data, ids, rng):
        u, y, c, a = (z[ids] for z in data)
        t = 1 / (1 + np.exp(0.4 - rng.normal(size=len(u))))
        noise = rng.normal(size=y.shape)
        z = y + (noise - y) * t[:, None, None]
        return tuple(mx.array(v, dtype=mx.float32) for v in (u, z, c, a, t, noise - y))

    def loss(p, u, z, c, a, t, target):
        dt = net.in_proj.weight.dtype
        delta = p(a)
        pred = net(
            z.astype(dt),
            (u + delta).astype(dt),
            t.astype(dt),
            c.astype(dt),
            mx.zeros_like(t).astype(dt),
        )
        return mx.mean((pred.astype(mx.float32) - target) ** 2) + 0.0001 * mx.mean(
            delta**2
        )

    grad = nn.value_and_grad(p, loss)
    rng = np.random.default_rng(108)
    probes = [batch(val, ids, rng) for ids in np.array_split(np.arange(len(val[0])), 6)]

    def score(shuffle=False):
        errs = []
        for u, z, c, a, t, y in probes:
            if shuffle:
                a = mx.concatenate([a[10:], a[:10]])
            errs.append(float(loss(p, u, z, c, a, t, y)) * len(a))
        return sum(errs) / len(val[0])

    out.mkdir(parents=True, exist_ok=False)
    report = dict(
        role=cfg["id"],
        anchor=sha(cfg["anchor"]),
        identity=sha(cfg["identity"]),
        manifest=sha(cfg["manifest"]),
        fields=FIELDS,
        mean=mean.tolist(),
        std=std.tolist(),
        patches=[len(trainset[0]), len(val[0])],
        history=[],
    )
    best = np.inf
    for i in range(steps + 1):
        if i:
            l, g = grad(
                p, *batch(trainset, rng.integers(len(trainset[0]), size=32), rng)
            )
            opt.update(p, g)
            mx.eval(p.parameters(), opt.state, l)
            if not np.isfinite(float(l)):
                raise ValueError("loss")
        if i % 30 == 0 or i == steps:
            v = score()
            row = dict(step=i, loss=v, shuffled=score(True) if i else v)
            print(row, flush=True)
            report["history"].append(row)
            if v < best:
                best = v
                report["step"] = i
                p.save_weights(str(out / "best.safetensors"))
                report["sha"] = sha(out / "best.safetensors")
            (out / "training.json").write_text(json.dumps(report, indent=2))


if __name__ == "__main__":
    os.umask(0o077)
    ap = argparse.ArgumentParser()
    ap.add_argument("profile", type=Path)
    ap.add_argument("out", type=Path)
    ap.add_argument("--steps", type=int, default=120)
    args = ap.parse_args()
    train(json.loads(args.profile.read_text()), args.out, args.steps)
