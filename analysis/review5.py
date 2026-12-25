"""Checks behind three suggestions of the SE review of the paper (CPU only; reads stored results, runs no model).

filter   RQ3: does the median filter repair more image-driven and joint failures than the one-pixel shift, a control?
         Pooled shares over all failures and on the RQ3 base (image oracle right on the seed), per task and per setting,
         with the exact McNemar test on the paired outcomes (each failure is scored under both).
random   RQ2: why does random sampling yield fewer joint failures? Share of the failures that change only one input, and
         share of joint failures among those that change both, for MMBA and random sampling. Two definitions:
           strength  the edit strengths of one part are all zero (the search never touched that input);
           decoded   the failing question equals the seed question, or the failing image equals the codec reconstruction
                     of the seed (nonzero strengths can decode to the seed itself).
         A failure that changes one input only cannot be joint. Confirmed failures with a stage-2 class only.
gen      RQ1/RQ2: is joint still the largest class if only failures count whose generated answer is also wrong
         (generation.csv: map_fail != truth, as in review3.py q1)? Counts and unrounded shares, joint against the next class.

  PYTHONPATH=. python analysis/review5.py [filter random gen]     # default: all; prints only
"""
from __future__ import annotations

import sys

import pandas as pd
from scipy.stats import binomtest

sys.path.insert(0, "analysis")
from rq1 import OUT, ROOT, wilson  # noqa: E402

RANDOM = ROOT.parent / "RQ1_RANDOM" / "analysis"
CLS = ("image", "text", "joint")
ZERO = 1e-9


def _b(s: pd.Series) -> pd.Series:
    return s.astype(str).str.lower().eq("true")


def share(m: pd.Series) -> str:
    lo, hi = wilson(int(m.sum()), len(m))
    return f"{100 * m.mean():6.2f}% [{100 * max(lo, 0):.0f}, {100 * min(hi, 1):.0f}] ({int(m.sum())}/{len(m)})"


def median_filter() -> None:
    r = pd.read_csv(OUT / "remedy.csv")
    d = r[["run", "task", "source", "cls"]].assign(median=_b(r.ok_fail_image), shift=_b(r.ok_fail_image_shift))
    d["base"] = d.run.map(_b(pd.read_csv(OUT / "oracles.csv").set_index("run").img_seed_top1))
    d = d[d.cls.isin(("image", "joint"))]

    def line(name: str, g: pd.DataFrame) -> None:
        only_m, only_s = int((g["median"] & ~g["shift"]).sum()), int((~g["median"] & g["shift"]).sum())
        p = binomtest(only_m, only_m + only_s).pvalue if only_m + only_s else 1.0
        print(f"  {name:28s} median {share(g['median'])}   shift {share(g['shift'])}   "
              f"only median {only_m}, only shift {only_s}, McNemar p = {p:.3f}")

    print("\n=== filter: image-driven and joint failures repaired by the median filter / by the one-pixel shift")
    line("all failures", d)
    line("RQ3 base", d[d.base])
    for t, g in d.groupby("task"):
        line(t, g)
    for k, g in d.groupby(["task", "cls", "source"]):
        line(" ".join(k), g)


def random_parts() -> None:
    p = pd.read_csv(RANDOM / "baseline_pairs.csv")
    parts = []
    for arm, path in (("mmba", OUT / "runs.csv"), ("random", RANDOM / "runs.csv")):
        c = p[[f"run_{arm}", f"cls_{arm}"]].set_axis(["run", "cls"], axis=1)
        parts.append(pd.read_csv(path).merge(c, on="run", validate="1:1").assign(arm=arm))
    d = pd.concat(parts, ignore_index=True)
    d = d[d.cls.isin(CLS)]
    d["joint"] = d.cls == "joint"
    one = {"strength": (d.aggr_img <= ZERO) | (d.aggr_txt <= ZERO), "decoded": (d.rmse_recon <= ZERO) | (d.lev_seed == 0)}
    for name, m in one.items():
        print(f"\n=== random, definition '{name}'")
        print(f"  joint failures that change only one input (must be 0): {int((m & d.joint).sum())}")
        for keys in (["task"], ["task", "sut"]):
            for k, g in d.groupby([*keys, "arm"]):
                o = m[g.index]
                print(f"  {' '.join(k):28s} joint, all {share(g.joint)}   one input only {share(o)}   "
                      f"joint, both changed {share(g.joint[~o])}")


def gen_classes() -> None:
    g = pd.read_csv(OUT / "generation.csv")
    print("\n=== gen: joint against the next class, unrounded")
    for name, x in (("all failures", g), ("generated answer also wrong", g[g.map_fail != g.truth])):
        print(f"  {name}")
        for (t, s), y in x.groupby(["task", "source"]):
            n = y.cls.value_counts().reindex(CLS, fill_value=0)
            o = n.drop("joint")
            print(f"    {t:9s} {s:10s} n = {len(y):3d}   joint {n.joint:3d} = {100 * n.joint / len(y):.3f}%   "
                  f"next: {o.idxmax()} {o.max():3d} = {100 * o.max() / len(y):.3f}%   difference {n.joint - o.max():+d}")


CHECKS = {"filter": median_filter, "random": random_parts, "gen": gen_classes}

if __name__ == "__main__":
    for q in sys.argv[1:] or CHECKS:
        CHECKS[q]()
