"""Test prioritisation from transfer: order the seeds of a target model by how many of the other two models failed on the
same seed (confirmed stage-1 boundary pair, runs.csv), and compare against a random order and an order by the target's
own seed margin g0 (low first).

Measures per target model x task: APFD (each failing seed is one fault, detected by exactly that seed;
APFD = 1 - sum(position of each failing seed) / (n m) + 1 / (2 n)) and the share of the target's failures among the first
25% of seeds. Ties are broken at random; random order and tie-broken orders are averaged over 1000 shuffles.
Orders: random; g0 (own seed margin, low first); transfer (number of other models failing, high first);
transfer+g0 (number of other models failing, ties by own g0 low first); optimal (all failing seeds first); per-count failure rate of the target.

  PYTHONPATH=. python analysis/prioritisation.py   # -> runs/RQ1/analysis/prioritisation.csv
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from rq1 import OUT, SUTS, TASKS

N_SHUF = 1000


def apfd(fail_in_order: np.ndarray) -> float:
    n, m = len(fail_in_order), fail_in_order.sum()
    pos = np.flatnonzero(fail_in_order) + 1
    return 1 - pos.sum() / (n * m) + 1 / (2 * n)


def top_share(fail_in_order: np.ndarray, frac: float = 0.25) -> float:
    k = int(round(frac * len(fail_in_order)))
    return fail_in_order[:k].sum() / fail_in_order.sum()


def evaluate(fail: np.ndarray, key: np.ndarray | None, rng: np.random.Generator) -> tuple[float, float]:
    """Mean APFD and top-25% share over N_SHUF orders sorted by key (ascending), ties broken at random."""
    a, t = [], []
    for _ in range(N_SHUF):
        r = rng.random(len(fail))
        order = np.lexsort((r,) if key is None else (r, key))
        a.append(apfd(fail[order])); t.append(top_share(fail[order]))
    return float(np.mean(a)), float(np.mean(t))


def main() -> None:
    d = pd.read_csv(OUT / "runs.csv")
    d["seed"] = d.run.str.extract(r"seed_(\d+)_", expand=False).astype(int)
    d["found"] = d.found.astype(bool)
    rng = np.random.default_rng(0)
    rows = []
    for t in TASKS:
        w = d[d.task == t].pivot(index="seed", columns="sut", values=["found", "g0"])
        for s in SUTS:
            others = [o for o in SUTS if o != s]
            fail = w["found"][s].to_numpy(bool)
            g0 = w["g0"][s].to_numpy(float)
            k = w["found"][others].sum(axis=1).to_numpy(int)
            r = dict(task=t, target=s, fail_rate=fail.mean())
            for name, key in (("random", None), ("g0", g0), ("transfer", -k), ("transfer_g0", -k * 1e6 + g0)):
                r[f"apfd_{name}"], r[f"top25_{name}"] = evaluate(fail, key, rng)
            best = np.sort(fail)[::-1]      # all failing seeds first: the upper bound of any order
            r["apfd_optimal"], r["top25_optimal"] = apfd(best), top_share(best)
            for c in range(3):    # failure rate of the target given c other models failed on the seed
                r[f"fail_rate_given_{c}"] = fail[k == c].mean() if (k == c).any() else np.nan
                r[f"seed_share_{c}"] = (k == c).mean()
            rows.append(r)
    P = pd.DataFrame(rows)
    P.to_csv(OUT / "prioritisation.csv", index=False)
    pd.set_option("display.width", 250)
    print(P.round(3).to_string(index=False))


if __name__ == "__main__":
    main()
