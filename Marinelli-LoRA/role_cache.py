"""Generate role-specific teacher-forced examples from local, speaker-isolated recordings."""

from pathlib import Path
import os, json, argparse
from role_profile import validate


def prepare(profile):
    cfg = json.loads(Path(profile).read_text())
    validate(cfg)
    os.environ.setdefault("MARINELLI_DATA", str(Path(cfg["model"]).parent))
    from prepare import encode, load_model, np, mx
    from prosody import sha

    mx.set_cache_limit(350 * 1024**2)
    model = load_model(cfg["model"])
    for row in json.loads(Path(cfg["manifest"]).read_text()):
        audio = Path(cfg["bank"]) / row["file"]
        out = Path(cfg["cache"]) / Path(row["file"]).with_suffix(".npz")
        out.parent.mkdir(parents=True, exist_ok=True)
        if not out.resolve().is_relative_to(Path(cfg["cache"]).resolve()):
            raise ValueError(out)
        h = sha(audio)
        if out.exists():
            with np.load(out) as z:
                if (
                    str(z.get("source", "")) == h
                    and str(z["text"]) == row["text"]
                    and str(z.get("role", "")) == cfg["id"]
                ):
                    continue
            raise ValueError(f"Cache differs: {out}. Use a fresh cache directory.")
        mu, y = encode(model, audio, row["text"])
        if not np.isfinite(mu).all() or not np.isfinite(y).all():
            raise ValueError(audio)
        tmp = out.with_suffix(".partial.npz")
        np.savez(tmp, mu=mu, y=y, text=row["text"], role=cfg["id"], source=h)
        tmp.replace(out)
        print(out.name, len(y), flush=True)


if __name__ == "__main__":
    os.umask(0o077)
    ap = argparse.ArgumentParser()
    ap.add_argument("profile", type=Path)
    prepare(ap.parse_args().profile)
