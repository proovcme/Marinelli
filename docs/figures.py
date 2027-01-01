"""Draw the README with local SVG primitives. The cover is illustrative."""

import math
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from demo import load, aggregate

paper = "#f7f0db"
dark = "#111b21"
orange = "#ff885b"
mint = "#90e1ce"
muted = "#adc1c5"


def new(h, label):
    return [
        f'<svg xmlns="http://www.w3.org/2000/svg" width="1200" height="{h}" viewBox="0 0 1200 {h}" role="img"><title>{label}</title><rect width="1200" height="{h}" fill="{dark}" rx="16"/>'
    ]


def text(x, y, value, size=20, color=paper, font="sans-serif", extra=""):
    return f'<text x="{x}" y="{y}" fill="{color}" font-family="{font}" font-size="{size}" {extra}>{value}</text>'


def line(x, y, w, z, color, width=1, opacity=1):
    return f'<path d="M{x} {y}L{w} {z}" stroke="{color}" stroke-width="{width}" opacity="{opacity}"/>'


def save(name, items):
    (ROOT / "assets" / name).write_text("\n".join(items + ["</svg>"]) + "\n")


def cover():
    s = new(356, "Marinelli — Cross-language dubbing on Apple Silicon")
    for x in range(600, 1160, 52):
        s.append(line(x, 44, x, 312, muted, 1, 0.1))
    for y in range(48, 310, 43):
        s.append(line(570, y, 1150, y, muted, 1, 0.1))
    for j in range(2):
        color = [orange, mint][j]
        for k in range(17):
            points = []
            for n in range(146):
                t = n / 145
                x = 570 + 580 * t
                amp = math.sin(t * math.pi) ** 1.4
                y = 177 + amp * (
                    89 * math.sin(9 * t + 2.7 * j + k * 0.064)
                    + 25 * math.sin(24 * t + 1.5 * j + k * 0.17)
                    + 15 * math.cos(44 * t + 0.28 * k)
                )
                points.append(f"{x:.0f},{y:.1f}")
            s.append(
                f'<polyline points="{" ".join(points)}" fill="none" stroke="{color}" stroke-width="1.6" opacity="{0.3 + k * 0.035:.2f}"/>'
            )
    s += [
        line(57, 62, 99, 62, orange, 4),
        text(115, 69, "SPEECH RESEARCH", 18, mint, "monospace", 'letter-spacing="3"'),
        text(49, 202, "Marinelli", 113, paper, "Georgia, serif", 'letter-spacing="-5"'),
        text(58, 256, "Cross-language dubbing", 31),
        text(
            59,
            305,
            "ITALIAN  /  RUSSIAN     ·     MLX  +  LoRA",
            16,
            muted,
            "monospace",
        ),
    ]
    save("cover.svg", s)


def plot():
    stats = aggregate(load())
    s = new(384, "Speaker similarity and pitch error on nine matched inputs per system")
    s.append(line(600, 42, 600, 344, muted, 1, 0.3))
    for x, metric, title, subtitle, scale, prec in [
        (48, "voice", "Сходство голоса  ↑", "Сходство · шкала графика 0–1", 1, 4),
        (648, "curve", "Ошибка интонации  ↓", "Контур F0 · от 0 до 4 полутонов", 4, 2),
    ]:
        s += [text(x, 65, title, 29), text(x, 102, subtitle, 19, muted)]
        for idx, (step, v) in enumerate(stats.items()):
            num = v[metric]
            y = 158 + idx * 78
            color = [muted, mint, orange][idx]
            s += [
                text(x, y + 7, ("База" if not step else f"Шаг {step}"), 21),
                line(x + 112, y, x + 420, y, "#2b393f", 20),
                line(x + 112, y, round(x + 112 + 308 * num / scale, 1), y, color, 20),
                text(
                    x + 437,
                    y + 7,
                    f"{num:.{prec}f}".replace(".", ","),
                    21,
                    color,
                    "monospace",
                ),
            ]
    save("results.svg", s)


if __name__ == "__main__":
    cover()
    plot()
