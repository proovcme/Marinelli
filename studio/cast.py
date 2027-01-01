from voice_match import *
import json, sys, ast, hashlib, shutil

root = base / "voices/M-2024/cast"


def write_json(dst, obj):
    tmp = dst.with_suffix(".partial")
    tmp.write_text(json.dumps(obj, ensure_ascii=False, indent=2))
    tmp.replace(dst)


def build():
    catalog = {}

    def add(role, name, style, a, b, text, src=None):
        folder = root / role
        folder.mkdir(exist_ok=True, parents=True)
        dest = folder / name
        if src:
            shutil.copyfile(src, dest.with_suffix(".wav"))
        else:
            x, s = sf.read(
                p / "center.wav", start=round(a * 16000), stop=round(b * 16000)
            )
            sf.write(dest.with_suffix(".wav"), x * 0.80 / max(abs(x)), s)
        dest.with_suffix(".txt").write_text(text)
        vec, hz, _, _ = features(*sf.read(dest.with_suffix(".wav")))
        np.save(dest.with_suffix(".npy"), vec)
        item = catalog.setdefault(
            role,
            dict(
                name={
                    "short": "Муссолини",
                    "D": "Д’Аннунцио",
                    "P": "Группа и массовка",
                }.get(role, role),
                type="group"
                if role == "P"
                else "known"
                if role in ("short", "D")
                else "provisional",
                samples=[],
            ),
        )
        item["samples"].append(
            dict(
                key=name,
                style=style,
                episode="S01E01",
                start=a,
                end=b,
                f0=round(hz, 1),
                text=text,
            )
        )

    for n, style, a, b in [
        ("opening", "тихо", 34.35, 40.98),
        ("soft", "спокойно", 2142.06, 2145.46),
        ("decl", "напор", 2101.47, 2105.55),
        ("short", "оратор", 2121.18, 2125.45),
    ]:
        f = ref(n)[0]
        add(
            "short",
            n,
            style,
            a,
            b,
            f.with_suffix(".txt").read_text(),
            f.with_suffix(".wav"),
        )
    for row in json.loads((p / "anchors.json").read_text()):
        add(row["role"], "anchor", "reference", row["start"], row["end"], row["text"])
    write_json(
        root / "cast.json",
        dict(
            series="M-2024",
            model_sha256=hashlib.sha256(Path("speaker.onnx").read_bytes()).hexdigest(),
            roles=catalog,
        ),
    )


class Cast:
    def __init__(self):
        self.roles = json.loads((root / "cast.json").read_text())["roles"]
        self.bank = {
            role: [
                (
                    root / role / s["key"],
                    np.load(root / role / (s["key"] + ".npy")),
                    s["f0"],
                )
                for s in info["samples"]
            ]
            for role, info in self.roles.items()
        }

    def match(self, vec, seconds):
        ranking = sorted(
            [
                (max(float(vec @ v) for path, v, h in samples), role)
                for role, samples in self.bank.items()
                if role != "P"
            ],
            reverse=True,
        )
        score, role = ranking[0]
        ok = seconds >= 1.8 and score >= 0.53 and score - ranking[1][0] >= 0.09
        return dict(
            candidate=role,
            similarity=round(score, 3),
            margin=round(score - ranking[1][0], 3),
            match=role if ok else None,
            review=not ok or self.roles[role]["type"] != "known",
        )

    def samples(self, role, a):
        return [
            x[0]
            for x in sorted(
                self.bank[role],
                key=lambda t: (
                    float(t[1] @ a[0]) - 0.022 * abs(12 * np.log2(t[2] / a[1]))
                    if a[1] and t[2]
                    else float(t[1] @ a[0])
                ),
                reverse=True,
            )
        ]


if __name__ == "__main__":
    if sys.argv[1] == "build":
        build()
    else:
        c = Cast()
        for f in sys.argv[1:]:
            x, s = sf.read(f)
            print(f, c.match(features(x, s)[0], len(x) / s))
