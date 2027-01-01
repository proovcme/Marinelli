from pathlib import Path
import json, time, html, os, wave


def report(p):
    d = p / "studio"
    rows = json.loads((p / "lines.json").read_text())
    status = json.loads((p / "status.json").read_text())
    met = {f.stem: json.loads(f.read_text()) for f in (d / "metadata").glob("*.json")}
    esc = html.escape
    original = d / "italian"
    original.mkdir(exist_ok=True)
    with wave.open(str(p / "center.wav")) as center:
        for row in rows:
            clip = original / (row["id"] + ".wav")
            if clip.exists() or row["id"] not in met:
                continue
            center.setpos(round(row["start"] * 16000))
            samples = center.readframes(round((row["end"] - row["start"]) * 16000))
            with wave.open(str(clip.with_suffix(".tmp")), "wb") as out:
                out.setparams(center.getparams())
                out.writeframes(samples)
            clip.with_suffix(".tmp").replace(clip)
    body = []
    for r in rows:
        i = r["id"]
        role = r["voice"]
        t = r["start"]
        m = met.get(i, {})
        tag = "готово" if m else "в очереди"
        if m.get("review"):
            tag = "проверить"
        if m.get("method") == "approved":
            tag = "выбрано"
        if m.get("method") == "retake":
            tag = "новый дубль"
        levels = "/".join(str(round(v * 100)) for v in m.get("levels", []))
        path = f"parts/{role}/{i}.wav"
        button = (
            f'<button onclick="play(this)" data-path="{path}">▶ {levels}</button>'
            if m
            else "…"
        )
        if m:
            button += (
                f' <button onclick="play(this)" data-path="italian/{i}.wav">IT</button>'
            )
        if role == "short" and m:
            if m.get("profile") == "guided-v2":
                group = m.get("group", "")
                title = (
                    "резерв"
                    if m.get("fallback")
                    else "монолог"
                    if len(m.get("group_ids", [])) > 1
                    else "синтез"
                )
                tag += f"<br>V2 · {title} {group}"
                if len(m.get("group_ids", [])) > 1:
                    raw = Path(m["source"]).relative_to(p)
                    button += f' <button onclick="play(this)" data-path="../{esc(str(raw))}">Вся фраза</button>'
                old = f"before-v2/{path}"
                if (d / old).exists():
                    button += (
                        f' <button onclick="play(this)" data-path="{old}">V1</button>'
                    )
            elif m.get("method") != "approved":
                tag += "<br>V1 · ждёт V2"
        pitch = m.get("pitch_check", {})
        if "original" in pitch:
            tag += f"<br>{pitch['original']} → {pitch['dub']} Гц"
        body.append(
            f'<tr class="{("review" if m.get("review") else "")}"><td>{int(t // 60):02}:{int(t % 60):02}</td><td>{esc(dict(short="Муссолини", D="Д’Аннунцио", P="Группа").get(role, role))}</td><td>{esc(r["text"])}</td><td>{button}</td><td>{tag}</td></tr>'
        )
    state = {
        "published": "В Jellyfin",
        "acting": "Озвучка",
        "mixing": "Сведение",
        "publishing": "Обновление Jellyfin",
    }.get(status.get("state"), "Озвучка")
    page = """<!doctype html><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1"><title>Муссолини · S01E01</title>
<style>body{font:16px/1.45 system-ui;background:#171919;color:#e8e4de;max-width:1100px;margin:2em auto;padding:0 20px}button{background:#334441;color:white;cursor:pointer;border:none;padding:.55em .9em;border-radius:6px;min-width:40px}td{padding:10px 6px;border-bottom:1px solid #444}progress{width:100%;accent-color:#edb369}.review td:last-child{color:#edb369}td:first-child{font-variant-numeric:tabular-nums}header{position:sticky;top:0;padding:12px 0;background:#171919}h1{font-size:24px}td:nth-child(3){width:48%}tr.active{background:#2c3837}audio{max-width:55%;height:34px;vertical-align:middle}</style>
<h1>Муссолини · Сезон 1 · Серия 1</h1>"""
    current = sum(m.get("profile") == "guided-v2" for m in met.values())
    pending = sum(
        r["voice"] == "short" and r["id"] not in ("0000", "0002") for r in rows
    )
    page += f'<header>Маринелли V2 · {current}/{pending} · всех версий · {state} · {len(met)} из {len(rows)} · обновлено {time.strftime("%H:%M:%S")} <button onclick="location.reload()">Обновить</button> <audio id="player" controls></audio><progress value="{len(met)}" max="{len(rows)}"></progress></header>'
    page += (
        """<p>Черновые голоса без фоновой дорожки. IT — фрагмент оригинала. На кнопках указаны проценты переноса интонации и громкости. Пометка «проверить» означает, что автоматика отметила возможную проблему.</p>
<label><input type=checkbox onchange="document.querySelectorAll('tr:not(.review)').forEach(r=>r.hidden=this.checked)"> Только на проверку</label><table>"""
        + "".join(body)
        + """</table><script>function play(el){document.querySelectorAll('tr').forEach(r=>r.classList.remove('active'));el.closest('tr').classList.add('active');let a=document.getElementById('player');a.src=el.dataset.path;a.play()}</script>"""
    )
    tmp = d / "index.new"
    tmp.write_text(page)
    tmp.replace(d / "index.html")
