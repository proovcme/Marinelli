"""Find a sequence of LoRA takes with consistent adjacent voice embeddings."""

import json, re, shutil
from difflib import SequenceMatcher
from itertools import groupby
from pathlib import Path
import numpy as np
import soundfile as sf
from lora_episode import g, p, d, anchor, single, rows, done, signature, write_json

bank = np.load(p / "monologue-22/guided/validation.npy")
center = g.features(*sf.read(anchor))[0]


def strict(a, b):
    def norm(s):
        return re.sub("[^а-яёa-z0-9]", "", s.lower())

    return SequenceMatcher(None, norm(a), norm(b), autojunk=False).ratio()


from expression import ref, transition


def candidates(group):
    target = " ".join(r["text"] for r in group)
    prev = [json.loads((d / "metadata" / f"{r['id']}.json").read_text()) for r in group]
    active = Path(prev[0]["source"])
    assert all(x["group"] == g.key(group) for x in prev)
    original = g.original(dict(start=group[0]["start"], end=group[-1]["end"]))
    hz0 = g.features(original, g.R)[1]
    choices = []
    for f in [active, *sorted(active.parent.glob("*-?.wav"))]:
        if choices and f == active:
            continue
        if f != active and not f.with_suffix(".asr.json").is_file():
            continue
        cfg = json.loads(f.with_suffix(".json").read_text())
        assert cfg["signature"] == signature and cfg["text"] == target
        hyp = json.loads(f.with_suffix(".asr.json").read_text())
        match = strict(target, hyp["text"])
        if f != active and match < max(0.82, prev[0]["strict"] - 0.012):
            continue
        y = g.read24(f)
        parts = g.divide(group, y, hyp)
        if not parts and len(group) == 1:
            parts = single(group[0], y, hyp)
        if not parts:
            continue
        if f != active and any(
            a["agreement"] < m["agreement"] - 0.015
            or a["speed"] > max(1.25, m["speed"])
            for (_, a), m in zip(parts, prev)
        ):
            continue
        v, hz, *_ = g.features(y, g.R)
        ident = float(np.median(bank @ v))
        sim = float(center @ v)
        if f != active and ident < prev[0]["identity"] - 0.08:
            continue
        speed = max(a["speed"] for _, a in parts)
        vs = [(*g.features(z, g.R)[:2], *ref(r)) for r, (z, a) in zip(group, parts)]
        inner = sum(transition(a, b) for a, b in zip(vs, vs[1:]))
        distance = min(8, abs(12 * np.log2(hz / hz0))) if hz0 and hz else 0
        delivery = g.delivery(original, y)
        quality = (
            -0.027 * distance
            - 1.65 * delivery["penalty"]
            + 1.5 * match
            + 0.78 * ident
            + 0.5 * sim
            - 0.42 * (speed - 1)
            - 0.15 * (hz > 235 and hz0 < 190)
            + inner
            + 0.025 * (f == active)
        )
        stats = dict(
            seed=cfg["seed"],
            identity=ident,
            consistency=sim,
            hz=hz,
            strict=match,
            sequence_score=quality,
            original_hz=hz0,
            delivery=delivery,
        )
        choices.append((quality, vs[0], vs[-1], f, parts, stats))
    assert choices and choices[0][3] == active
    return choices, prev


def solve(scene, commit):
    sets = [candidates(group) for group in scene]
    paths = [(x[0], [j]) for j, x in enumerate(sets[0][0])]
    for k, (takes, _) in enumerate(sets[1:]):
        paths = [
            max(
                (v + x[0] + transition(sets[k][0][i][2], x[1]), path + [j])
                for i, (v, path) in enumerate(paths)
            )
            for j, x in enumerate(takes)
        ]
    path = max(paths)[1]
    changes = []
    for group, (takes, old), j in zip(scene, sets, path):
        if j == 0:
            continue
        _, _, _, f, parts, stats = takes[j]
        changes.append([g.key(group), old[0]["source"], str(f)])
        if not commit:
            continue
        for r, (z, a), m in zip(group, parts, old):
            i = r["id"]
            for file in [d / "parts/short" / f"{i}.wav", d / "metadata" / f"{i}.json"]:
                backup = d / "before-sequence" / file.name
                if not backup.exists():
                    shutil.copy2(file, backup)
            m.pop("rank", None)
            m.update(stats, source=str(f), review=True, **a)
            g.wav(d / "parts/short" / f"{i}.wav", z)
            write_json(d / "metadata" / f"{i}.json", m)
    return changes


def optimize(commit=False):
    if (d / "sequence.json").exists():
        return
    (d / "before-sequence").mkdir(exist_ok=True)
    changes = []
    scene = []
    for r in rows + [{"voice": "end"}]:
        lead = r["voice"] == "short" and done(r)
        if scene and (not lead or r["start"] - scene[-1]["end"] > 2):

            def group_id(x):
                return json.loads((d / "metadata" / f"{x['id']}.json").read_text())[
                    "group"
                ]

            groups = [list(v) for _, v in groupby(scene, group_id)]
            if commit or all(g.key(chunk) == group_id(chunk[0]) for chunk in groups):
                changes += solve(groups, commit)
            scene = []
        if lead:
            scene.append(r)
    print("sequence changes", len(changes), [x[0] for x in changes[:10]], flush=True)
    if commit:
        write_json(d / "sequence.json", changes)


if __name__ == "__main__":
    optimize()


def repair_boundaries():
    """Generate an extra fixed-anchor reading where adjacent voiced phrases diverge."""
    import __main__ as worker

    if not hasattr(worker, "model"):
        return
    lead = [x for x in rows if x["voice"] == "short"]
    vectors = {}
    for a, b in zip(lead, lead[1:]):
        if b["start"] - a["end"] > 1.5:
            continue
        for r in (a, b):
            i = r["id"]
            if i not in vectors:
                vectors[i] = g.features(*sf.read(d / "parts/short" / f"{i}.wav"))[0]
        if float(vectors[a["id"]] @ vectors[b["id"]]) >= 0.43:
            continue
        for r in (a, b):
            i = r["id"]
            m = json.loads((d / "metadata" / f"{i}.json").read_text())
            if m["method"] != "single":
                continue
            for seed in [357, 118]:
                f = worker.generate([r], seed, False)
                if f:
                    g.transcribe(f)


def repair_noisy_groups():
    """Give loud or noisy monologues another take without the noisy scene prompt."""
    import __main__ as worker

    if not hasattr(worker, "model"):
        return
    from collections import defaultdict
    from noise100 import clean

    members = defaultdict(list)
    for r in rows:
        if r["voice"] == "short":
            m = json.loads((d / "metadata" / f"{r['id']}.json").read_text())
            members[m["group"]].append(r)
    for name, group in members.items():
        m = json.loads((d / "metadata" / f"{group[0]['id']}.json").read_text())
        if len(group) < 2:
            continue
        noisy = any(
            clean(d / "parts/short" / f"{r['id']}.wav")[1]["method"] == "preserve"
            for r in group
        )
        if not (noisy or m["hz"] > 230 or m["identity"] < 0.27):
            continue
        for seed in [357, 118]:
            f = worker.generate(group, seed, False)
            if f:
                g.transcribe(f)
