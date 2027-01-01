"""Recompute the paired experiment with the Python standard library only."""

import csv
import math
from pathlib import Path
from statistics import mean

DATA = Path(__file__).resolve().parent / "data" / "paired.csv"
STEPS = (0, 40, 100)
METRICS = ("voice", "bank", "curve", "change", "level", "pause", "exact")


def load(path=DATA):
    records = {}
    with path.open(encoding="utf-8", newline="") as stream:
        for row in csv.DictReader(stream):
            key = row["scene"], int(row["seed"]), int(row["step"])
            if key in records:
                raise ValueError(f"Duplicate observation {key}")
            values = {k: float(row[k]) for k in METRICS}
            if not all(map(math.isfinite, values.values())) or values["exact"] not in (
                0,
                1,
            ):
                raise ValueError(f"Invalid measurements {key}")
            records[key] = values
    expected = {(c, s, k) for c in "ABC" for s in (357, 118, 911) for k in STEPS}
    if set(records) != expected:
        raise ValueError("Expected 3 scenes × 3 seeds × 3 systems")
    return records


def aggregate(records, scene=None):
    rows = {}
    for step in STEPS:
        takes = [
            x
            for (c, _, n), x in records.items()
            if n == step and (scene is None or c == scene)
        ]
        rows[step] = {metric: mean(x[metric] for x in takes) for metric in METRICS}
        rows[step]["matches"] = int(sum(x["exact"] for x in takes))
        rows[step]["n"] = len(takes)
    return rows


def main():
    data = load()
    for scene in [None, "A", "B", "C"]:
        print(f"\n{scene or 'All'}    Voice ↑    F0 error ↓    Shift error ↓    ASR")
        for step, x in aggregate(data, scene).items():
            print(
                f"{step:3}   {x['voice']:.4f}        {x['curve']:.2f} st          {x['change']:.2f} st    {x['matches']}/{x['n']}"
            )
    for metric, sign in [("voice", 1), ("curve", -1)]:
        wins = sum(
            sign * (data[c, s, 100][metric] - x[metric]) > 0
            for (c, s, k), x in data.items()
            if k == 0
        )
        print(f"Step 100 beats baseline on {metric}: {wins}/9 matched comparisons")


if __name__ == "__main__":
    main()
