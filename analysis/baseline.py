"""RQ1 baseline: MMBA vs random search under the same seeds, budget and sampler (runs/RQ1_RANDOM, optimizer.algorithm
random; its stage-1 boundary pair comes from the tester's post-hoc common-scale bisection, then stage 2 as in MMBA).
Both arms are measured with the RQ1 loaders of analysis/rq1.py (run_row, ImageMetrics, stage2_class, wilson), with the
run root as a parameter; each root keeps its own per-run cache <root>/analysis/runs.csv (the MMBA cache is the one
analysis/rq1.py writes).

Pairing: per model x task on the seed item (stats.json seed_metadata.item; the seed index of the run name must agree).
Only seeds FINISHED in both arms are compared: stats.json present and, if a boundary pair was found, stage2_isolation.json
present. Runs of a seed repeated in one arm: the latest (run-name timestamp) is used. n per arm (finished / all started)
is reported, so partially finished queues are visible.

Per model x task:
  - failure rate per arm with Wilson 95% CI;
  - exact McNemar test on the paired outcomes: b = MMBA found and random not, c = random found and MMBA not,
    p = two-sided exact binomial on min(b, c) of b + c (p = 1 if b + c = 0); Holm over the six model x task tests;
  - model calls to the first failure (first_cross.json eval_idx): median over successful runs, and censored view: share
    of ALL paired runs with a failure found within 250 / 500 / 1500 calls;
  - closeness of the failing input to the seed (medians over successful runs): MS-SSIM vs the codec reconstruction,
    question chrF++, edited characters (Levenshtein distance of the failing question to the seed question); equilibrium |g| of the failing (fail) and passing (hold) input of the boundary pair;
  - class shares after stage 2 (image / text / redundant / joint / unconfirmed), as % of the found failures.
Stability and validity of the random failures are out of scope.

  PYTHONPATH=. python analysis/baseline.py                         # MMBA = runs/RQ1, random = runs/RQ1_RANDOM
  PYTHONPATH=. python analysis/baseline.py --random runs/RQ1 --out <dir>   # sanity check: both arms MMBA (p = 1)
  -> <out>/baseline.csv (default runs/RQ1_RANDOM/analysis/baseline.csv) and a printed summary
"""
from __future__ import annotations

import argparse
import glob
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import binomtest

sys.path.insert(0, "analysis")
from rq1 import SUTS, TASKS, ImageMetrics, run_row, stage2_class, wilson  # noqa: E402

CLASSES = ("image", "text", "redundant", "joint", "unconfirmed")
WITHIN = (250, 500, 1500)
ARMS = ("mmba", "random")
MEASURES = ("first_failure_eval", "msssim_recon", "chrf_seed", "lev_seed", "g_on", "g_off", "evals")


def _finished(run: Path) -> bool:
    if not (run / "stats.json").exists():
        return False
    bp = run / "stage1_boundary_pair.json"
    if not bp.exists():
        return False
    import json
    try:
        j = json.loads(bp.read_text())
    except json.JSONDecodeError:              # being written by the running queue
        return False
    return not (j.get("failure") and j.get("confirmed")) or (run / "stage2_isolation.json").exists()


def collect(root: Path) -> tuple[pd.DataFrame, pd.DataFrame]:
    """(finished runs, measured with rq1.run_row; started runs per model x task). Cache <root>/analysis/runs.csv."""
    started = sorted({str(Path(p).parent) for p in glob.glob(str(root / "runs" / "*" / "*" / "*" / "*.json"))}
                     | {str(Path(p).parent) for p in glob.glob(str(root / "runs" / "*" / "*" / "*" / "*.parquet"))})
    st = pd.DataFrame([dict(run=r, task=Path(r).parts[-3], sut=Path(r).parts[-2]) for r in started],
                      columns=["run", "task", "sut"])
    runs = [r for r in started if _finished(Path(r))]
    cache = root / "analysis" / "runs.csv"
    old = pd.read_csv(cache) if cache.exists() else pd.DataFrame(columns=["run"])
    todo = [r for r in runs if r not in set(old.run)]
    if todo:
        im = ImageMetrics()
        old = pd.concat([old, pd.DataFrame([run_row(Path(r), im) for r in todo])], ignore_index=True)
        cache.parent.mkdir(parents=True, exist_ok=True)
        old.to_csv(cache, index=False)
    df = old[old.run.isin(runs)].copy()
    for c in MEASURES:                             # run_row fills these only for runs with a failure
        if c not in df:
            df[c] = np.nan
    df["found"] = df.found.astype(str).str.lower().eq("true")
    df["seed_idx"] = df.run.map(lambda r: int(Path(r).name.split("_seed_")[1].split("_")[0]))
    df["ts"] = df.run.map(lambda r: int(Path(r).name.rsplit("_", 1)[1]))
    df = df.sort_values("ts").drop_duplicates(["task", "sut", "item"], keep="last")
    df["cls"] = [stage2_class(r) if f else None for r, f in zip(df.run, df.found)]
    df.loc[df.found & df.cls.isna(), "cls"] = "unconfirmed"
    return df.reset_index(drop=True), st


def paired(m: pd.DataFrame, r: pd.DataFrame) -> pd.DataFrame:
    keep = ["task", "sut", "item", "seed_idx", "run", "found", "first_failure_eval", "msssim_recon", "chrf_seed", "lev_seed",
            "g_on", "g_off", "cls", "evals"]
    p = m[keep].merge(r[keep], on=["task", "sut", "item"], suffixes=("_mmba", "_random"), validate="1:1")
    bad = p[p.seed_idx_mmba != p.seed_idx_random]
    if len(bad):
        print(f"WARNING: {len(bad)} pairs whose seed index differs between arms (paired on item)")
    return p


def holm(ps: list[float]) -> list[float]:
    ps = np.asarray(ps, float)
    ok = ~np.isnan(ps)
    out = np.full(len(ps), np.nan)
    idx = np.argsort(np.where(ok, ps, np.inf))
    m, run = int(ok.sum()), 0.0
    for rank, i in enumerate(idx[:m]):
        run = max(run, min(1.0, (m - rank) * ps[i]))
        out[i] = run
    return out.tolist()


def table(p: pd.DataFrame, started: dict, finished: dict) -> pd.DataFrame:
    rows = []
    for t in TASKS:
        for s in SUTS:
            g = p[(p.task == t) & (p.sut == s)]
            n = len(g)
            r = dict(task=t, sut=s, n_paired=n)
            for a in ARMS:
                r[f"n_started_{a}"] = started[a].get((t, s), 0)
                r[f"n_finished_{a}"] = finished[a].get((t, s), 0)
            if n == 0:
                rows.append(r); continue
            b = int((g.found_mmba & ~g.found_random).sum())
            c = int((~g.found_mmba & g.found_random).sum())
            r.update(b=b, c=c, p_mcnemar=1.0 if b + c == 0 else float(binomtest(min(b, c), b + c, 0.5).pvalue))
            for a in ARMS:
                found = g[f"found_{a}"]
                f = g[found]
                k = int(found.sum())
                lo, hi = wilson(k, n)
                r.update({f"fail_{a}": 100 * k / n, f"fail_{a}_lo": 100 * lo, f"fail_{a}_hi": 100 * hi,
                          f"calls_first_{a}": f[f"first_failure_eval_{a}"].median()})
                ffe = g[f"first_failure_eval_{a}"]
                for w in WITHIN:
                    r[f"within{w}_{a}"] = 100 * float((found & (ffe <= w)).sum()) / n
                r.update({f"msssim_{a}": f[f"msssim_recon_{a}"].median(), f"chrf_{a}": f[f"chrf_seed_{a}"].median(),
                          f"lev_{a}": f[f"lev_seed_{a}"].median(),
                          f"g_fail_{a}": f[f"g_on_{a}"].abs().median(), f"g_hold_{a}": f[f"g_off_{a}"].abs().median()})
                for cl in CLASSES:
                    r[f"cls_{cl}_{a}"] = 100 * float((f[f"cls_{a}"] == cl).mean()) if k else np.nan
            rows.append(r)
    df = pd.DataFrame(rows)
    if "p_mcnemar" in df:
        df["p_holm"] = holm(df.p_mcnemar.tolist())
    return df


def summary(df: pd.DataFrame) -> str:
    f = lambda x, d=0: "--" if pd.isna(x) else f"{x:.{d}f}"
    out = []
    for r in df.to_dict("records"):
        head = (f"{r['task']:8s} {r['sut']:9s} paired n={r['n_paired']} "
                f"(finished/started mmba {r['n_finished_mmba']}/{r['n_started_mmba']}, "
                f"random {r['n_finished_random']}/{r['n_started_random']})")
        out.append(head)
        if not r["n_paired"]:
            continue
        out.append(f"   McNemar b={int(r['b'])} (mmba only) c={int(r['c'])} (random only) p={r['p_mcnemar']:.3g} "
                   f"p_holm={r['p_holm']:.3g}")
        for a in ARMS:
            cls = " ".join(f"{cl[:4]} {f(r[f'cls_{cl}_{a}'])}" for cl in CLASSES)
            out.append(f"   {a:6s} fail {f(r[f'fail_{a}'])}% [{f(r[f'fail_{a}_lo'])}, {f(r[f'fail_{a}_hi'])}] | "
                       f"first fail med {f(r[f'calls_first_{a}'])} calls, within 250/500/1500: "
                       f"{f(r[f'within250_{a}'])}/{f(r[f'within500_{a}'])}/{f(r[f'within1500_{a}'])}% | "
                       f"MS-SSIM {f(r[f'msssim_{a}'], 2)} chrF++ {f(r[f'chrf_{a}'], 2)} edit {f(r[f'lev_{a}'])} chars | "
                       f"|g| fail {f(r[f'g_fail_{a}'], 2)} hold {f(r[f'g_hold_{a}'], 2)} | classes % {cls}")
    return "\n".join(out)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--mmba", default="runs/RQ1")
    ap.add_argument("--random", default="runs/RQ1_RANDOM")
    ap.add_argument("--out", default=None, help="output dir (default <random>/analysis)")
    a = ap.parse_args()
    roots = dict(mmba=Path(a.mmba), random=Path(a.random))
    data, started, finished = {}, {}, {}
    for arm, root in roots.items():
        df, st = collect(root)
        data[arm] = df
        started[arm] = st.groupby(["task", "sut"]).size().to_dict()
        finished[arm] = df.groupby(["task", "sut"]).size().to_dict()
    p = paired(data["mmba"], data["random"])
    T = table(p, started, finished)
    out = Path(a.out) if a.out else roots["random"] / "analysis"
    out.mkdir(parents=True, exist_ok=True)
    T.to_csv(out / "baseline.csv", index=False)
    p.to_csv(out / "baseline_pairs.csv", index=False)
    print(summary(T))
    print(f"\n-> {out / 'baseline.csv'} (per model x task), {out / 'baseline_pairs.csv'} (per paired seed)")


if __name__ == "__main__":
    main()
