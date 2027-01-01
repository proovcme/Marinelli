"""Measure paired E08 trials and build local blind listening page."""

from e08 import cases, seeds, work, inputs
import os, json, html, random
from pathlib import Path
import numpy as np
import parselmouth as pm
import soundfile as sf
from difflib import SequenceMatcher
import re


def clean(s):
    return re.sub("[^а-яёa-z0-9]", "", s.lower())


scenes = dict(inputs())
os.chdir(Path(__file__).resolve().parents[1] / "studio")
from vox_compare import clip, sr

dest = Path("compare/LoRA/E08")
dest.mkdir(exist_ok=True, parents=True)
steps = (0, 40, 100)
titles = {0: "База", 40: "Шаг 40", 100: "Шаг 100"}


def pitch(f, t):
    snd = pm.Sound(str(f)).convert_to_mono()
    p = snd.to_pitch(time_step=0.01, pitch_floor=72, pitch_ceiling=320)
    hz = p.selected_array["frequency"]
    return [
        round(float(np.median(hz[(hz > 0) & mask])), 1)
        for mask in (p.xs() < t, p.xs() >= t)
    ]


def measure():
    data = []
    for name, (ref, _, _, text) in scenes.items():
        cut, n = cases[name][-2:]
        orig = pitch(ref, cut)
        target = [clean(x) for x in text.split() if clean(x)]
        for seed in seeds:
            conditions = []
            for step in steps:
                f = work / name / str(step) / "answer" / f"guided-{seed}.wav"
                if not f.with_suffix(".json").exists():
                    continue
                settings = json.loads(f.with_suffix(".settings.json").read_text())
                assert text == settings["text"] and settings["seed"] == seed
                conditions.append(settings["conditioning"])
                assert conditions[-1] == conditions[0]
                m = json.loads(f.with_suffix(".json").read_text())
                words = json.loads(f.with_suffix(".asr.json").read_text())["words"]
                heard = [clean(w[0]) for w in words]
                mapping = {
                    i + k: j + k
                    for i, j, size in SequenceMatcher(
                        None, target, heard, autojunk=False
                    ).get_matching_blocks()
                    for k in range(size)
                }
                if n not in mapping:
                    print("check split", name, step, seed, heard)
                boundary = words[mapping.get(n, n)][1]
                h = pitch(f, boundary)
                shift = lambda x: 12 * np.log2(x[1] / x[0])
                data.append(
                    dict(
                        name=name,
                        seed=seed,
                        step=step,
                        voice=m["scene"],
                        bank=m["bank"],
                        curve=m["delivery"]["curve_st"],
                        level=m["delivery"]["level_db"],
                        pause=m["delivery"]["pause_mismatch"],
                        exact=int(target == heard),
                        asr=m["asr"],
                        original=orig,
                        ru=h,
                        change=round(float(abs(shift(orig) - shift(h))), 2),
                        duration=m["seconds"],
                        path=str(f),
                    )
                )
    return data


def summary(data):
    for name in [*cases, "all"]:
        for k in steps:
            r = [
                x
                for x in data
                if (name == "all" or x["name"] == name) and x["step"] == k
            ]
            if r:
                print(
                    name,
                    k,
                    len(r),
                    *[
                        round(float(np.mean([x[key] for x in r])), 4)
                        for key in [
                            "voice",
                            "bank",
                            "curve",
                            "change",
                            "level",
                            "pause",
                            "exact",
                        ]
                    ],
                )
    for x in data:
        if not x["exact"]:
            print(x["name"], x["seed"], x["step"], x["asr"])


if __name__ == "__main__":
    data = measure()
    summary(data)
    (work / "report.json").write_text(
        json.dumps(data, ensure_ascii=False, indent=2, allow_nan=False)
    )


def render(data):
    rng = random.Random(801)
    page = [
        """<!doctype html><html lang="ru"><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1">
<title>Маринелли · 08</title>
<style>body{background:#121612;color:#eee9d9;font:17px/1.5 system-ui;max-width:920px;margin:auto;padding:24px}h1{font:42px Georgia}section{margin:40px 0;border-top:1px solid #878a79}article{padding:14px 0;border-bottom:1px solid #343b34}button{background:#28372e;color:#eef8e7;border:1px solid #788577;border-radius:20px;padding:8px 18px;font:inherit;cursor:pointer;margin:4px}button:hover,.on{background:#d5ecac;color:#132615}summary,small{color:#bccead;cursor:pointer}details{margin-top:10px}audio{width:100%;margin-top:12px}header{position:sticky;top:0;background:#121612;padding-bottom:8px}table{border-collapse:collapse;font-variant-numeric:tabular-nums}td,th{padding:4px 8px;text-align:left}th{font-weight:500;color:#bccead}</style>
<h1>Маринелли · серия 08</h1>
<p>Сравните голос, переход между фразами и произношение. В каждой строке порядок А, Б и В перемешан. Нажмите на букву, чтобы послушать дубль.</p>
<header><audio id="player" controls></audio></header>"""
    ]
    for name, (ref, _, _, text) in scenes.items():
        group = [x for x in data if x["name"] == name]
        if len(group) != 9:
            continue
        sounds = [clip(ref)] + [clip(Path(x["path"])) for x in group]
        gain = min(1.0, 0.96 / max(max(abs(x)) for x in sounds))
        sounds = [x * gain for x in sounds]

        def write(fn, x):
            sf.write(dest / f"{name}-{fn}.wav", x, sr, subtype="PCM_24")

        write("IT", sounds[0])
        page.append(
            f'<section><h2>{html.escape(text)}</h2><button data-a="{name}-IT.wav">Оригинал</button> <small>F0 {group[0]["original"][0]} → {group[0]["original"][1]} Гц</small>'
        )
        seq = []
        for i, seed in enumerate(seeds):
            batch = group[3 * i : 3 * i + 3]
            assert [x["step"] for x in batch] == list(steps) and all(
                x["seed"] == seed for x in batch
            )
            seq.extend([sounds[0], *sounds[1 + 3 * i : 4 + 3 * i]])
            order = rng.sample(range(3), 3)
            page.append(f"<article>Сид {seed}　")
            rows = []
            for letter, j in zip("АБВ", order):
                x = batch[j]
                write(f"{seed}-{letter}", sounds[1 + i * 3 + j])
                page.append(
                    f'<button data-a="{name}-{seed}-{letter}.wav">{letter}</button>'
                )
                rows.append(
                    f"<tr><td>{letter}</td><td>{titles[x['step']]}</td><td>{x['voice']:.3f}</td><td>{x['curve']:.2f}</td><td>{x['ru'][0]} → {x['ru'][1]}</td></tr>"
                )
            page.append(
                '<details><summary>Открыть версии и замеры</summary><div style="overflow:auto"><table><tr><th></th><th>Версия</th><th>Сходство</th><th>Ошибка F0, полутоны</th><th>Высота, Гц</th></tr>'
                + "".join(rows)
                + "</table></div>"
                + "".join(
                    f"<p>{letter} · {html.escape(batch[j]['asr'])}</p>"
                    for letter, j in zip("АБВ", order)
                    if not batch[j]["exact"]
                )
                + "</details></article>"
            )
        page.append("</section>")
        write(
            "all",
            np.concatenate(
                [
                    np.r_[x, np.zeros(sr if i % 4 == 3 else sr // 2)]
                    for i, x in enumerate(seq)
                ]
            ),
        )
    page.append(
        """<script>const p=document.querySelector('audio');document.querySelectorAll('button').forEach(b=>b.onclick=()=>{document.querySelectorAll('.on').forEach(x=>x.classList.remove('on'));b.classList.add('on');p.src=b.dataset.a;p.play()})</script></html>"""
    )
    (dest / "index.html").write_text("".join(page))


if __name__ == "__main__" and len(data) == 27:
    render(data)


def stability(data):
    from voice_match import features
    from itertools import combinations

    for step in steps:
        similarities = []
        for scene in cases:
            vectors = [
                features(*sf.read(x["path"]))[0]
                for x in data
                if x["step"] == step and x["name"] == scene
            ]
            assert len(vectors) == len(seeds)
            similarities.extend(float(a @ b) for a, b in combinations(vectors, 2))
        print("within-scene similarity", step, round(np.mean(similarities), 4))


if __name__ == "__main__" and len(data) == 27:
    stability(data)
