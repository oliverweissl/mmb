"""Wilson 95% confidence intervals for the RQ1 failure rate (confirmed stage-1 boundary pair per run) and for each RQ2
class share (share of the classified failures, and share of all runs) per model x task, plus chi-square tests of whether
the class shares (and the failure rates) differ between the three models within a task. Classes that never occur in a
task are dropped from its contingency table; the smallest expected count is reported because chi-square is unreliable
below 5, and for that case an exact-ish Monte-Carlo p-value (permutation of the class labels, 100000 draws) is given too.

  PYTHONPATH=analysis python analysis/ci.py   # -> runs/RQ1/analysis/ci.csv, runs/RQ1/analysis/ci_tests.csv
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from scipy.stats import chi2_contingency

from rq1 import OUT, SUTS, TASKS, wilson
from rq2 import CLS


def mc_pvalue(tab: np.ndarray, stat: float, draws: int = 100000, seed: int = 0) -> float:
    """P-value of the chi-square statistic under random reassignment of the labels with fixed margins."""
    rng = np.random.default_rng(seed)
    rows = np.repeat(np.arange(tab.shape[0]), tab.sum(1))
    cols = np.repeat(np.arange(tab.shape[1]), tab.sum(0))
    exp = np.outer(tab.sum(1), tab.sum(0)) / tab.sum()
    hit = 0
    for _ in range(draws // 1000):
        perm = np.array([rng.permutation(cols) for _ in range(1000)])
        t = np.zeros((1000,) + tab.shape)
        np.add.at(t, (np.arange(1000)[:, None], rows[None, :], perm), 1)
        hit += (((t - exp) ** 2 / exp).sum((1, 2)) >= stat - 1e-9).sum()
    return (hit + 1) / (draws + 1)


def test(tab: np.ndarray) -> dict:
    tab = tab[:, tab.sum(0) > 0]
    chi2, p, dof, exp = chi2_contingency(tab, correction=False)
    return dict(chi2=chi2, dof=dof, p=p, min_expected=exp.min(), p_mc=mc_pvalue(tab, chi2) if exp.min() < 5 else np.nan)


def main() -> None:
    runs = pd.read_csv(OUT / "runs.csv")
    runs["found"] = runs.found.astype(bool)
    fail = pd.read_csv(OUT / "failures.csv")
    rows, tests = [], []
    for t in TASKS:
        for s in SUTS:
            g, f = runs[(runs.task == t) & (runs.sut == s)], fail[(fail.task == t) & (fail.sut == s)]
            k, n = int(g.found.sum()), len(g)
            r = dict(task=t, sut=s, runs=n, failures=k, classified=len(f), fail_rate=k / n)
            r["fail_lo"], r["fail_hi"] = wilson(k, n)
            for c in CLS:
                kc = int((f.cls == c).sum())
                r[f"{c}_share"] = kc / len(f)
                r[f"{c}_lo"], r[f"{c}_hi"] = wilson(kc, len(f))
                r[f"{c}_of_runs"] = kc / n
                r[f"{c}_of_runs_lo"], r[f"{c}_of_runs_hi"] = wilson(kc, n)
            rows.append(r)
        ft = fail[fail.task == t]
        tab = np.array([[((ft.sut == s) & (ft.cls == c)).sum() for c in CLS] for s in SUTS])
        tests.append(dict(task=t, test="class shares x model", **test(tab)))
        if t == "imagenet":   # text-driven failures are rare on ImageNet: image vs joint only
            tests.append(dict(task=t, test="image/joint shares x model", **test(tab[:, [CLS.index("image"), CLS.index("joint")]])))
        rt = runs[runs.task == t]
        tab = np.array([[((rt.sut == s) & rt.found).sum(), ((rt.sut == s) & ~rt.found).sum()] for s in SUTS])
        tests.append(dict(task=t, test="failure rate x model", **test(tab)))
    C, T = pd.DataFrame(rows), pd.DataFrame(tests)
    C.to_csv(OUT / "ci.csv", index=False)
    T.to_csv(OUT / "ci_tests.csv", index=False)
    pd.set_option("display.width", 250); pd.set_option("display.max_columns", 50)
    print(C.round(3).to_string(index=False)); print(T.to_string(index=False))


if __name__ == "__main__":
    main()
