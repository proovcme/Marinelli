"""Recompute the neutral speech experiment from non-audio observations."""
import csv
import math
from pathlib import Path
from statistics import mean

DATA = Path(__file__).parent / "data" / "neutral.csv"
CONDITIONS = {
    "A": ("base", "lora100", "joint", "id40", "id80"),
    "B": ("base", "lora100", "joint", "id80"),
}
TRIALS = {("eggs", 118), ("eggs", 357), ("window", 642)}


def load(path=DATA):
    with path.open(encoding="utf-8", newline="") as stream:
        return list(csv.DictReader(stream))


def aggregate(rows):
    groups = {(ref, model): {} for ref, models in CONDITIONS.items() for model in models}
    for row in rows:
        key = row["reference"], row["model"]
        trial = row["text"], int(row["seed"])
        if key not in groups or trial not in TRIALS or trial in groups[key]:
            raise ValueError(f"Unknown or duplicate observation {key} {trial}")
        sim, asr = float(row["similarity"]), float(row["asr_agreement"])
        if not (math.isfinite(sim) and -1 <= sim <= 1 and 0 <= asr <= 1):
            raise ValueError(f"Invalid measurement {key} {trial}")
        groups[key][trial] = (sim, asr)
    if any(set(group) != TRIALS for group in groups.values()):
        raise ValueError("Incomplete paired comparison")
    return {key: tuple(map(mean, zip(*group.values()))) for key, group in groups.items()}


if __name__ == "__main__":
    print("Reference  Model      Similarity  ASR agreement")
    for (ref, model), (sim, asr) in aggregate(load()).items():
        print(f"{ref:<10} {model:<10} {sim:>8.3f} {asr:>14.3f}")
