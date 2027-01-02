"""One private workspace per performance. Sources are pointers, never training rows."""

from pathlib import Path
import argparse, json, os, re


def create(root, role, person, part, sources=()):
    if (
        not re.fullmatch("[a-z0-9][a-z0-9_-]{0,62}", role)
        or not person.strip()
        or not part.strip()
    ):
        raise ValueError("Expected a unique role ID, person and part")
    d = Path(root).resolve() / role
    d.mkdir(mode=0o700, parents=True, exist_ok=False)
    for name in ["bank", "cache", "runs"]:
        (d / name).mkdir(mode=0o700)
    cfg = dict(
        id=role,
        person=person,
        part=part,
        sources=list(dict.fromkeys(sources)),
        model=None,
        identity=str(d / "identity.safetensors"),
        anchor=str(d / "anchor.wav"),
        bank=str(d / "bank"),
        manifest=str(d / "manifest.json"),
        cache=str(d / "cache"),
    )
    dest = d / "profile.json"
    dest.write_text(json.dumps(cfg, ensure_ascii=False, indent=2))
    (d / "manifest.json").write_text("[]")
    return dest


def validate(cfg):
    if not cfg.get("model") or not Path(cfg["model"]).is_dir():
        raise ValueError("Missing model directory")
    for key in ["identity", "anchor", "manifest"]:
        if not Path(cfg[key]).is_file():
            raise ValueError("Missing " + key)
    for key in ["bank", "cache"]:
        if not Path(cfg[key]).is_dir():
            raise ValueError("Missing " + key)
    seen = set()
    splits = {"train": set(), "val": set()}
    for row in json.loads(Path(cfg["manifest"]).read_text()):
        key = row["file"]
        if (
            not key
            or key in seen
            or not row["text"].strip()
            or row.get("role", cfg["id"]) != cfg["id"]
        ):
            raise ValueError("Duplicate, empty or mismatched row")
        p = Path(cfg["bank"]).resolve()
        src = (p / key).resolve()
        if (
            Path(key).is_absolute()
            or ".." in Path(key).parts
            or not src.is_relative_to(p)
            or not src.is_file()
        ):
            raise ValueError("Recording outside bank or missing")
        if src == Path(cfg["anchor"]).resolve():
            raise ValueError("Anchor used in dataset")
        seen.add(key)
        splits[row["split"]].add(row["episode"])
    if not all(splits.values()) or splits["train"] & splits["val"]:
        raise ValueError("Need separate training and validation episodes")
    return len(seen)


if __name__ == "__main__":
    os.umask(0o077)
    ap = argparse.ArgumentParser()
    ap.add_argument("root", type=Path)
    ap.add_argument("id")
    ap.add_argument("person")
    ap.add_argument("part")
    ap.add_argument("--source", action="append", default=[])
    a = ap.parse_args()
    print(create(a.root, a.id, a.person, a.part, a.source))
