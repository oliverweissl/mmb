"""RQ2, minimal witnesses: how often stage 2 leaves a part that fails on its own at its full stage-1 scale.

Population: the image-driven and text-driven RQ1 failures. Each has one single-part bisection in stage2_isolation.json
(part = the failure's class, other = "zero", that is, the other part clean). mu_on is the smallest failing scale of the
part, relative to its stage-1 value (1 = not shrunk). Full scale: mu_on >= 0.999 = 1 - eps, the bisection tolerance.
Joint failures are left out: neither part fails on its own.

  PYTHONPATH=. python analysis/full_scale.py      # CPU; prints shares (%) with Wilson 95% intervals
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, "analysis")
from rq1 import OUT, wilson  # noqa: E402

FULL = 0.999


def collect() -> pd.DataFrame:
    f = pd.read_csv(OUT / "failures.csv")
    rows = []
    for r in f[f.cls.isin(("image", "text"))].itertuples():
        iso = json.loads((Path(r.run) / "stage2_isolation.json").read_text())
        b = [x for x in iso["bisections"] if x["part"] == r.cls and x["other"] == "zero" and x["confirmed"]]
        assert len(b) == 1, r.run
        rows.append(dict(task=r.task, sut=r.sut, cls=r.cls, full=b[0]["mu_on"] >= FULL))
    return pd.DataFrame(rows)


def line(name: str, s: pd.Series) -> str:
    lo, hi = wilson(int(s.sum()), len(s))
    return f"{name:18s} {100 * s.mean():5.1f} [{100 * lo:.0f}, {100 * hi:.0f}]  ({int(s.sum())}/{len(s)})"


def main() -> None:
    d = collect()
    print(f"mu_on >= {FULL}, per class over both tasks (the paper's numbers)")
    for c, g in d.groupby("cls"):
        print(line(c, g.full))
    print("\nper task and class")
    for (t, c), g in d.groupby(["task", "cls"]):
        print(line(f"{t} {c}", g.full))


if __name__ == "__main__":
    main()
