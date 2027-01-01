from prepare import local, modelpath, load_model, mx, np, Path, json, time
from adapter import attach, tree_flatten
import mlx.nn as nn, mlx.optimizers as optim
import argparse


def dataset(rows):
    result = []
    for r in rows:
        with np.load(local / "cache" / Path(r["file"]).with_suffix(".npz")) as z:
            assert str(z["text"]) == r["text"]
            y = z["y"]
            prev = np.concatenate([np.zeros_like(y[:1]), y[:-1]])
            result.append((z["mu"], y, prev))
    return tuple(np.concatenate(v) for v in zip(*result))


def batch(data, n, rng):
    k = rng.integers(len(data[0]), size=n)
    mu, x, c = [a[k] for a in data]
    t = 1 / (1 + np.exp(0.4 - rng.normal(size=n)))
    noise = rng.normal(size=x.shape)
    u = t[:, None, None]
    return tuple(
        mx.array(a, dtype=mx.float32)
        for a in ((1 - u) * x + u * noise, mu, t, c, noise - x)
    )


def loss(net, z, mu, t, cond, target):
    dt = net.in_proj.weight.dtype
    forecast = net(
        z.astype(dt),
        mu.astype(dt),
        t.astype(dt),
        cond.astype(dt),
        mx.zeros_like(t).astype(dt),
    )
    return mx.mean(mx.square(forecast.astype(mx.float32) - target))


def save(net, dst):
    f = dst.with_suffix(".partial.safetensors")
    mx.save_safetensors(str(f), dict(tree_flatten(net.trainable_parameters())))
    f.replace(dst)


def train(args):
    rng = np.random.default_rng(2027)
    mx.random.seed(2027)
    mx.set_cache_limit(384 * 1024**2)
    rows = json.loads((local / args.dataset).read_text())
    train = [r for r in rows if r["split"] == "train"]
    val = [r for r in rows if r["split"] == "val"]
    assert (
        train
        and val
        and max(r["episode"] for r in train) <= 6
        and all(r["episode"] == 7 for r in val)
    )
    output = local / args.run
    output.mkdir(exist_ok=False)
    (output / "manifest.json").write_text(
        json.dumps(rows, ensure_ascii=False, indent=2)
    )
    data = dataset(train)
    held = dataset(val)
    valid_rng = np.random.default_rng(500)
    probes = [batch(held, args.batch, valid_rng) for _ in range(10)]
    m = load_model(str(modelpath))
    assert not m.feat_decoder.mean_mode
    net = attach(m)
    n = sum(v.size for _, v in tree_flatten(net.trainable_parameters()))
    print(
        "parameters",
        n,
        "clips",
        len(train),
        len(val),
        "patches",
        len(data[0]),
        len(held[0]),
        flush=True,
    )
    opt = optim.AdamW(learning_rate=args.lr, weight_decay=0.01)
    grad = nn.value_and_grad(net, loss)

    def validate():
        return float(mx.mean(mx.stack([loss(net, *sample) for sample in probes])))

    base = validate()
    best = base
    history = []
    started = time.monotonic()
    print("base", base, flush=True)
    for step in range(1, args.steps + 1):
        l, g = grad(net, *batch(data, args.batch, rng))
        g, norm = optim.clip_grad_norm(g, 1.0)
        opt.update(net, g)
        mx.eval(net.trainable_parameters(), opt.state, l, norm)
        assert np.isfinite(float(l) + float(norm))
        if step == 1 or step % args.interval == 0 or step == args.steps:
            err = validate()
            assert np.isfinite(err)
            row = dict(
                step=step,
                loss=float(l),
                val=err,
                grad=float(norm),
                peakGB=round(mx.get_peak_memory() / 1e9, 3),
                seconds=round(time.monotonic() - started, 1),
            )
            history.append(row)
            print(row, flush=True)
            save(net, output / "last.safetensors")
            save(net, output / f"step-{step:04d}.safetensors")
            if err < best:
                best = err
                save(net, output / "best.safetensors")
            (output / "metrics.json").write_text(
                json.dumps(
                    dict(
                        config=vars(args),
                        params=n,
                        base=base,
                        best=best,
                        history=history,
                    ),
                    indent=2,
                )
            )
    print("finished", base, best, flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--run", default="v1")
    p.add_argument("--dataset", default="selected.json")
    p.add_argument("--steps", type=int, default=200)
    p.add_argument("--batch", type=int, default=24)
    p.add_argument("--interval", type=int, default=20)
    p.add_argument("--lr", type=float, default=0.00018)
    train(p.parse_args())
