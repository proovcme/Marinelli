import os

"""Generate a local listening page from completed LoRA parts."""

from pathlib import Path
import json, html

d = Path(os.environ["MARINELLI_JOB"]) / "lora100"
rows = [
    r
    for r in json.loads((d.parent / "lines.json").read_text())
    if r["voice"] == "short"
]
items = []
for r in rows:
    i = r["id"]
    meta = d / "metadata" / (i + ".json")
    if not meta.exists():
        continue
    m = json.loads(meta.read_text())
    t = int(r["start"])
    items.append(
        f'<section><div><b>{t // 60:02d}:{t % 60:02d}</b> {html.escape(r["text"])}<br><small>Сид {m["seed"]} · сходство с банком {m["identity"]:.2f} · {m["hz"]:.0f} Гц</small></div><audio controls preload="none" src="parts/short/{i}.wav"></audio></section>'
    )
stage = (
    "Сведено"
    if (d / "RENDERED").exists()
    else "Сведение"
    if len(items) == len(rows)
    else "Подготовка дублей"
)
page = (
    f"""<!doctype html><html lang="ru"><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1"><title>Маринелли · LoRA 100</title><style>body{{font:17px/1.5 system-ui;background:#161c20;color:#efeee8;max-width:980px;margin:auto;padding:20px}}h1{{font:36px Georgia}}small,b{{color:#c6dca5}}section{{display:flex;align-items:center;justify-content:space-between;gap:12px;flex-wrap:wrap;padding:16px 0;border-top:1px solid #454c52}}div{{max-width:630px}}audio{{max-width:100%}}</style><h1>Маринелли · серия 1 · LoRA 100</h1><p>{stage} · {len(items)} из {len(rows)} блоков роли. Обновите страницу для проверки прогресса. Здесь только голос, без финального сведения.</p>"""
    + "".join(items)
    + "</html>"
)
tmp = d / "index.tmp"
tmp.write_text(page)
tmp.replace(d / "index.html")
print(stage, len(items), len(rows))
