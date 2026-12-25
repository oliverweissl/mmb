"""Hand labels against the question-validity oracle (sheets and key: study/oracle_labels/make_sheets.py).

Written and committed before any label existed; the measures below are fixed and all of them are reported.
Oracle = the paper's question rule (qn_fail_ok): valid <-> the labeller's "same". The human label is the reference.
For every labeller separately (none is preferred, labels are not merged):
  1 agreement: share of pairs with the same decision, 95% Wilson interval; on the balanced sheet and weighted to the
    original mix of failures (weights in the key; Wilson interval at Kish's effective sample size (sum w)^2 / sum w^2);
  2 Cohen's kappa, on the sheet and weighted, 95% percentile bootstrap over the pairs (10,000 resamples, fixed seed);
  3 both error directions: "wrongly rejected" = share labelled same among the pairs the oracle calls invalid, "wrongly
    accepted" = share labelled different among those it calls valid; sheet and weighted, same intervals as 1;
  4 measures 1-3 per method, and Fisher's exact test between the methods for each of the three shares (sheet);
  5 share of all POPE failures (RQ3 base) that keep the question's meaning, per method, by the labels and by the oracle on
    the same pairs, weighted; an unchanged question counts as same;
  6 sensitivity of measures 1-3: without the pairs that look identical to a reader (only invisible or look-alike
    characters differ), and for the two other rules of the project (lenient; one typo in 3-letter words). The sheet is
    balanced on the paper's rule only, so the results for the other rules are descriptive.
With two filled sheets: agreement (Wilson) and kappa between the labellers, on the sheet.
A sheet without any label counts as not filled. A partly filled sheet stops the script, unless --allow-missing, which
leaves the open pairs out and prints their number.

  PYTHONPATH=. python analysis/oracle_labels.py [--allow-missing] [--list] [sheet1.csv sheet2.csv]
--list also prints every pair on which a labeller and the oracle differ, with the comment.
"""
from __future__ import annotations

import csv
import io
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import fisher_exact

sys.path.insert(0, "analysis")
from rq1 import wilson  # noqa: E402

HERE = Path("study/oracle_labels")
KEYDIR = HERE / "KEY_do_not_open_before_labelling"
LABELS = {"same": True, "s": True, "different": False, "d": False}


def read_sheet(path: Path, key: pd.DataFrame, i: int) -> pd.DataFrame | None:
    text = path.read_text(encoding="utf-8-sig")
    head = next(ln for ln in text.splitlines() if ln.strip('"').startswith("number"))
    rows = list(csv.reader(io.StringIO(text), delimiter=max(",;\t", key=head.count)))
    at = next(j for j, r in enumerate(rows) if r and r[0] == "number")
    rows = [r + [""] * 5 for r in rows[at + 1:] if any(c.strip() for c in r)]
    d = pd.DataFrame([r[:5] for r in rows], columns=["n", "q0", "q", "raw", "comment"])
    d["n"] = d.n.astype(float).astype(int)
    d["raw"] = d.raw.str.strip().str.lower()
    bad = d[~d.raw.isin([*LABELS, ""])]
    if len(bad):
        sys.exit(f"{path}: label is neither same nor different in number {bad.n.tolist()}")
    m = key.merge(d, left_on=f"number_labeller{i}", right_on="n", validate="1:1")
    if not len(m) == len(key) == len(d):
        sys.exit(f"{path}: rows are missing or doubled")
    moved = m[(m.q0 != m.q_seed) | (m.q != m.q_fail)]
    if len(moved):
        sys.exit(f"{path}: the questions of number {moved.n.tolist()} were changed; restore them (git diff)")
    if (m.raw == "").all():
        return None
    if (m.raw == "").any():
        if "--allow-missing" not in sys.argv:
            sys.exit(f"{path}: no label yet for number {sorted(m.n[m.raw == ''].tolist())}")
        print(f"{path.name}: {(m.raw == '').sum()} pairs without a label left out")
    m = m[m.raw != ""].copy()
    m["human"] = m.raw.map(LABELS).astype(bool)
    return m


def kappa(a, b, w) -> float:
    a, b, w = np.asarray(a, bool), np.asarray(b, bool), np.asarray(w, float) / np.sum(w)
    pa, pb = w[a].sum(), w[b].sum()
    pe = pa * pb + (1 - pa) * (1 - pb)
    return float((w[a == b].sum() - pe) / (1 - pe)) if 1 - pe > 1e-12 else float("nan")


def kappa_ci(a, b, w) -> str:
    a, b, w = np.asarray(a, bool), np.asarray(b, bool), np.asarray(w, float)
    rng = np.random.default_rng(0)
    lo, hi = np.nanpercentile([kappa(a[j], b[j], w[j]) for j in rng.integers(0, len(a), (10000, len(a)))], [2.5, 97.5])
    return f"{kappa(a, b, w):.2f} [{lo:.2f}, {hi:.2f}]"


def share(x, w=None) -> str:
    x = np.asarray(x, bool)
    if not len(x):
        return "no pairs"
    w = np.ones(len(x)) if w is None else np.asarray(w, float)
    p, n = w[x].sum() / w.sum(), w.sum() ** 2 / (w ** 2).sum()
    lo, hi = wilson(p * n, n)
    return f"{100 * p:.0f}% [{100 * max(lo, 0):.0f}, {100 * min(hi, 1):.0f}]"


def measures(m: pd.DataFrame, title: str, rule: str = "oracle") -> None:
    o, h = m[rule].astype(bool), m.human
    print(f"  {title} ({len(m)} pairs)")
    for name, w in (("sheet", pd.Series(1.0, m.index)), ("original mix", m.weight)):
        print(f"    {name:12s} agreement {share(o == h, w)} | kappa {kappa_ci(o, h, w)} | wrongly rejected "
              f"{share(h[~o], w[~o])} | wrongly accepted {share(~h[o], w[o])}")


def report(m: pd.DataFrame, design: dict) -> None:
    measures(m, "all")
    arms = {a: m[m.method == a] for a in ("mmba", "random")}
    for a, g in arms.items():
        measures(g, a)
    for name, hit in (("agreement", lambda g: g.oracle == g.human),
                      ("wrongly rejected", lambda g: g.human[~g.oracle]),
                      ("wrongly accepted", lambda g: ~g.human[g.oracle])):
        x = [hit(g) for g in arms.values()]
        p = fisher_exact([[int(v.sum()), int((~v).sum())] for v in x])[1]
        print(f"  {name}, mmba vs random: {x[0].sum()}/{len(x[0])} vs {x[1].sum()}/{len(x[1])}, Fisher p = {p:.3g}")
    for a, g in arms.items():
        same, tot = design["question_unchanged"][a], design["failures_in_base"][a]
        f = lambda v: 100 * (same + (tot - same) * g.weight[v].sum() / g.weight.sum()) / tot
        print(f"  {a}: the question keeps its meaning in {f(g.human):.0f}% of all POPE failures by the labels, "
              f"{f(g.oracle):.0f}% by the oracle (weighted, question only)")
    measures(m[~m.looks_identical], "without pairs that look identical")
    measures(m, "lenient rule", "oracle_lenient")
    measures(m, "rule with one typo in 3-letter words", "oracle_typo3")
    if "--list" in sys.argv:
        for r in m[m.oracle != m.human].itertuples():
            print(f"  differs: {ascii(r.q_seed)} -> {ascii(r.q_fail)} | label {r.raw}, oracle "
                  f"{'valid' if r.oracle else 'invalid'}, {r.method} {r.model} | {r.comment}")


def main() -> None:
    key = pd.read_csv(KEYDIR / "key.csv")
    design = json.loads((KEYDIR / "design.json").read_text())
    paths = [Path(a) for a in sys.argv[1:] if not a.startswith("--")] or \
        [HERE / "sheets" / f"sheet_labeller{k}.csv" for k in (1, 2)]
    got = {i: read_sheet(p, key, i) for i, p in enumerate(paths, 1)}
    got = {i: m for i, m in got.items() if m is not None}
    if not got:
        sys.exit("no labels yet")
    for i, m in got.items():
        print(f"Labeller {i} against the oracle")
        report(m, design)
    if len(got) == 2:
        b = got[1].merge(got[2], on="q_fail", suffixes=("_1", "_2"))
        print(f"Labeller 1 against labeller 2 ({len(b)} pairs): agreement {share(b.human_1 == b.human_2)} | kappa "
              f"{kappa_ci(b.human_1, b.human_2, np.ones(len(b)))}")


if __name__ == "__main__":
    main()
