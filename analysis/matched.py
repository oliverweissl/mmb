"""Matched-margin control baseline, analysis (CPU) of study/matched/matched.py: is "a meaningless control repairs the
failure" only a consequence of sitting close to the boundary?

One observation = one boundary input x one of the five controls. fail side: the failing input x- (remedy.csv,
triage_more.csv), event = the control repairs it; pass side: the passing input x+ of the same pair (matched shards), event
= the control breaks it. Both events are "the control changes whether the answer is correct".
  1. raw rates per side, and share of inputs changed by at least one control;
  2. rates per |g| bin, and the difference fail - pass standardised to common bin weights (per bin: the smaller of the two
     sides' counts, i.e. the overlap), 95% CI by bootstrap over failures (a pair stays together);
  3. logistic regression event ~ side + log2(|g| + 1/16) + control + sut x task, standard errors clustered by failure;
     odds ratio of the fail side;
  4. shift of the margin under a control, g(control) - g(alone), per side: > 0 is towards the true answer.
Wilson intervals treat observations as independent and are descriptive; inference uses 2 and 3.
An input must start on its side: x+ whose margin is exactly 0 and whose answer is already wrong by argmax cannot be broken
and is dropped (63 of 741; kept in "sens: x+ ties kept"), as is a pair whose stored margins are not reproduced.
Population: all 741 failures ("all"), and the RQ3 base (image oracle right on the seed) as a check.

  PYTHONPATH=. taskset -c 0-3,8-31 python analysis/matched.py
Outputs: runs/RQ1/analysis/matched.csv (one row per input x control), matched_bins.csv, matched_summary.csv
"""
from __future__ import annotations

import sys

import numpy as np
import pandas as pd

sys.path.insert(0, "analysis")
from rq1 import OUT, wilson  # noqa: E402

CONTROLS = ("image_noise", "image_shift", "text_ctrl", "lower_first", "double_space")
EDGES = [-1e-9, 0.125, 0.25, 0.5, 1.0, 2.0, np.inf]
LABELS = ["0-0.125", "0.125-0.25", "0.25-0.5", "0.5-1", "1-2", ">2"]
B = 2000


def _b(s: pd.Series) -> pd.Series:
    return s.astype(str).str.lower().eq("true")


def load() -> tuple[pd.DataFrame, pd.DataFrame]:
    m = pd.concat([pd.read_csv(p) for p in sorted((OUT / "matched").glob("*__*.csv"))], ignore_index=True)
    rem = pd.read_csv(OUT / "remedy.csv").set_index("run")
    tri = pd.read_csv(OUT / "triage_more.csv").set_index("run")
    base = _b(pd.read_csv(OUT / "oracles.csv").set_index("run").img_seed_top1)
    rows = []
    for r in m.itertuples():
        for c in CONTROLS:
            src = rem if c in ("image_noise", "image_shift", "text_ctrl") else tri
            k = dict(run=r.run, sut=r.sut, task=r.task, cls=r.cls, base=bool(base[r.run]), control=c)
            gc = float(src.at[r.run, f"g_fail_{c}"])
            rows.append(dict(k, side="fail", g=r.g_on, g_ctrl=gc, start_ok=str(r.wrong_on).lower() == "true",
                             event=str(src.at[r.run, f"ok_fail_{c}"]).lower() == "true"))
            rows.append(dict(k, side="pass", g=r.g_off, g_ctrl=getattr(r, f"g_off_{c}"),
                             start_ok=str(r.wrong_off).lower() == "false",
                             event=str(getattr(r, f"flip_off_{c}")).lower() == "true"))
    d = pd.DataFrame(rows)
    d["absg"] = d.g.abs()
    d["bin"] = pd.cut(d.absg, EDGES, labels=LABELS)
    d["shift"] = d.g_ctrl - d.g
    return m, d


def standardised(n: np.ndarray, k: np.ndarray) -> tuple[float, float]:
    """Rates of the fail and pass side at common |g|-bin weights (overlap: min of the two counts). n, k: bins x 2."""
    w = n.min(1).astype(float)
    if w.sum() == 0:
        return np.nan, np.nan
    r = np.divide(k, n, out=np.zeros_like(k, float), where=n > 0)
    return tuple((w[:, None] * r).sum(0) / w.sum())


def matched(d: pd.DataFrame, rng) -> dict:
    """Standardised rates and bootstrap CI of their difference, resampling failures."""
    runs = {r: i for i, r in enumerate(d.run.unique())}
    n = np.zeros((len(runs), len(LABELS), 2)); k = np.zeros_like(n)
    i, b, s = d.run.map(runs).to_numpy(), d.bin.cat.codes.to_numpy(), (d.side == "pass").to_numpy(int)
    np.add.at(n, (i, b, s), 1); np.add.at(k, (i, b, s), d.event.to_numpy(float))
    f, p = standardised(n.sum(0), k.sum(0))
    bs = []
    for _ in range(B):
        w = np.bincount(rng.integers(0, len(runs), len(runs)), minlength=len(runs)).astype(float)
        a, c = standardised(np.tensordot(w, n, 1), np.tensordot(w, k, 1))
        bs.append(a - c)
    lo, hi = np.nanpercentile(bs, [2.5, 97.5])
    return dict(m_fail=100 * f, m_pass=100 * p, diff=100 * (f - p), lo=100 * lo, hi=100 * hi)


def odds(d: pd.DataFrame) -> dict:
    import statsmodels.formula.api as smf
    e = d.assign(y=d.event.astype(int), fail=(d.side == "fail").astype(int), lg=np.log2(d.absg + 1 / 16),
                 cell=d.sut + d.task, rid=pd.factorize(d.run)[0])
    f = "y ~ fail + lg" + (" + C(control)" if e.control.nunique() > 1 else "") + (" + C(cell)" if e.cell.nunique() > 1 else "")
    r = smf.logit(f, e).fit(disp=0, maxiter=200, cov_type="cluster", cov_kwds=dict(groups=e.rid))
    lo, hi = np.exp(r.conf_int().loc["fail"])
    return dict(OR=float(np.exp(r.params["fail"])), OR_lo=float(lo), OR_hi=float(hi), p=float(r.pvalues["fail"]),
                OR_margin=float(np.exp(r.params["lg"])))


def main() -> None:
    m, d = load()
    d.to_csv(OUT / "matched.csv", index=False)
    full, bad = d, set(m[~_b(m.repro)].run)
    print("not reproduced:", m[~_b(m.repro)][["run", "g_on_stored", "g_on", "g_off_stored", "g_off"]].to_dict("records"))
    d = d[d.start_ok & ~d.run.isin(bad)]
    print(f"{len(m)} failures; margins not reproduced: {int((~_b(m.repro)).sum())}; "
          f"x- not wrong alone: {int((~_b(m.wrong_on)).sum())}; x+ wrong alone: {int(_b(m.wrong_off).sum())}")
    chk = pd.read_csv(OUT / "remedy.csv").set_index("run").g_fail_none
    print("x- margin differs from remedy.csv:", int((m.g_on - m.run.map(chk)).abs().gt(1e-3).sum()))
    print("|g| alone, median [IQR]:", {s: [round(float(v), 3) for v in g.drop_duplicates("run").absg.quantile([.5, .25, .75])]
                                      for s, g in d.groupby("side")})
    rng = np.random.default_rng(0)
    groups = [("all", d), ("RQ3 base", d[d.base])]
    groups += [(t, d[d.task == t]) for t in ("imagenet", "pope")]
    groups += [(f"{t} {s}", d[(d.task == t) & (d.sut == s)]) for t in ("imagenet", "pope") for s in ("qwen", "internvl", "ministral")]
    groups += [(f"class {c}", d[d.cls == c]) for c in ("image", "text", "joint")]
    groups += [(f"{t} {c}", d[(d.task == t) & (d.cls == c)]) for t in ("imagenet", "pope") for c in ("image", "text", "joint")]
    groups += [(f"control {c}", d[d.control == c]) for c in CONTROLS]
    # sensitivity: without the one-pixel shift; events by the sign of the margin (ties g = 0 dropped before and after);
    # the first version with the tied x+ kept
    groups.append(("sens: no shift", d[d.control != "image_shift"]))
    s = full[~full.run.isin(bad) & (full.g != 0) & (full.g_ctrl != 0)]
    groups.append(("sens: sign of g, no ties", s.assign(event=np.sign(s.g) != np.sign(s.g_ctrl))))
    groups.append(("sens: x+ ties kept", full))
    out, bins = [], []
    for name, g in groups:
        F, P = g[g.side == "fail"], g[g.side == "pass"]
        r = dict(group=name, failures=g.run.nunique(), fail=100 * F.event.mean(), passing=100 * P.event.mean(),
                 any_fail=100 * F.groupby("run").event.any().mean(), any_pass=100 * P.groupby("run").event.any().mean(),
                 **matched(g, rng), shift_fail=F["shift"].median(), shift_pass=P["shift"].median(),
                 absshift_fail=F["shift"].abs().median(), absshift_pass=P["shift"].abs().median())
        if min(int(F.event.sum()), int(P.event.sum())) >= 10:     # too few events: no odds ratio
            r.update(odds(g))
        out.append(r)
        for (b, s), h in g.groupby(["bin", "side"], observed=True):
            k, n = int(h.event.sum()), len(h)
            lo, hi = wilson(k, n)
            bins.append(dict(group=name, bin=b, side=s, k=k, n=n, rate=100 * k / n, lo=100 * lo, hi=100 * hi))
    o, bn = pd.DataFrame(out), pd.DataFrame(bins)
    o.to_csv(OUT / "matched_summary.csv", index=False); bn.to_csv(OUT / "matched_bins.csv", index=False)
    pd.set_option("display.width", 260); pd.set_option("display.max_columns", 40)
    print("\nfail/passing: raw % of input x control changed; any_*: % of inputs changed by at least one control;"
          "\nm_*: % at common |g| weights; diff [lo, hi]: matched difference, bootstrap over failures; OR: fail side at equal |g|")
    print(o.round({"OR": 2, "OR_lo": 2, "OR_hi": 2, "OR_margin": 2, "p": 5, "shift_fail": 3, "shift_pass": 3,
                   "absshift_fail": 3, "absshift_pass": 3}).round(3).to_string(index=False, float_format=lambda x: f"{x:.3g}"))
    print("\nper |g| bin, all failures: % changed [Wilson 95%] (n)")
    a = bn[bn.group == "all"]
    a = a.assign(txt=[f"{r.rate:.0f} [{r.lo:.0f}, {r.hi:.0f}] ({r.n})" for r in a.itertuples()])
    print(a.pivot(index="bin", columns="side", values="txt").reindex(LABELS).to_string())
    print(f"-> {OUT / 'matched.csv'}, matched_bins.csv, matched_summary.csv")


if __name__ == "__main__":
    main()
