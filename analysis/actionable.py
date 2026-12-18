"""Actionable failures: valid (independent oracles, analysis/oracles.py) AND stable (not repaired by a meaningless change).

Stable: none of the three meaningless changes of runs/RQ1/analysis/remedy.csv repairs the failure (ok_fail_image_noise,
ok_fail_image_shift, ok_fail_text_ctrl all False). Valid: the image oracle keeps the truth on the failing image AND the
normalised question rule (qn_fail_ok; variant qn_fail_ok3: 3-letter words may carry one typo). Actionable = valid AND
stable; also as a share of the 192 seeds per model x task. Stability against the failure margin |g_on| and lambda* of the
stage-1 boundary pair (stage1_boundary_pair.json), and against transfer (another model right on the seed, wrong on x-).

  PYTHONPATH=. python analysis/actionable.py      # runs/RQ1/analysis/actionable.csv (one row per failure)
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import mannwhitneyu

sys.path.insert(0, "analysis")
from rq1 import OUT, SUTS, TASKS  # noqa: E402

N_SEEDS = 192
CTRL = ["ok_fail_image_noise", "ok_fail_image_shift", "ok_fail_text_ctrl"]
CLS = ("image", "text", "joint")


def build() -> pd.DataFrame:
    rem = pd.read_csv(OUT / "remedy.csv")[["run", "q_fail", "q_seed"] + CTRL]
    orc = pd.read_csv(OUT / "oracles.csv")
    df = orc[["run", "task", "sut", "cls", "truth", "img_fail_top1", "qn_fail_ok", "qn_fail_ok3", "transfers"]].merge(
        rem, on="run", how="inner", validate="1:1")
    df = df.merge(pd.read_csv(OUT / "failures.csv")[["run", "wrong"]], on="run", how="left")
    bp = [json.loads((Path(r) / "stage1_boundary_pair.json").read_text()) for r in df.run]
    df["g_on"] = [abs(b["on"]["g"]) for b in bp]
    df["lam_on"] = [b["lam_on"] for b in bp]
    b = lambda c: df[c].astype(str).str.lower().eq("true")
    df["stable"] = ~(b(CTRL[0]) | b(CTRL[1]) | b(CTRL[2]))
    df["valid"] = b("img_fail_top1") & b("qn_fail_ok")
    df["valid3"] = b("img_fail_top1") & b("qn_fail_ok3")
    df["actionable"] = df.valid & df.stable
    df["actionable3"] = df.valid3 & df.stable
    df["transfers"] = b("transfers")
    return df


def pct(x) -> str:
    return f"{100 * np.mean(np.asarray(x, float)):.0f}" if len(x) else "--"


def auc(x, y) -> str:
    """P(a stable failure has the larger value), from the Mann-Whitney U, with its two-sided p."""
    if len(x) == 0 or len(y) == 0:
        return "--"
    u, p = mannwhitneyu(x, y, alternative="two-sided")
    return f"{u / (len(x) * len(y)):.2f} (p={p:.2g})"


def main() -> None:
    df = build()
    df.to_csv(OUT / "actionable.csv", index=False)
    rows = []
    for t in TASKS:
        for s in SUTS:
            g = df[(df.task == t) & (df.sut == s)]
            r = dict(task=t, sut=s, stable=pct(g.stable), valid=pct(g.valid), valid3=pct(g.valid3),
                     actionable=pct(g.actionable), actionable3=pct(g.actionable3),
                     act_of_seeds=f"{100 * g.actionable.sum() / N_SEEDS:.0f}",
                     act3_of_seeds=f"{100 * g.actionable3.sum() / N_SEEDS:.0f}",
                     stable_tr=pct(g[g.transfers].stable), stable_notr=pct(g[~g.transfers].stable))
            for c in CLS:
                h = g[g.cls == c]
                r[f"stable_{c}"], r[f"act_{c}"], r[f"act3_{c}"] = pct(h.stable), pct(h.actionable), pct(h.actionable3)
            rows.append(r)
    pd.set_option("display.width", 250)
    print(pd.DataFrame(rows).to_string(index=False))
    print("\nper task x class (pooled over models)")
    print(df.groupby(["task", "cls"])[["stable", "valid", "valid3", "actionable", "actionable3"]]
          .agg(lambda x: round(100 * x.mean())).to_string())
    print("\nstability vs margin |g_on| and lambda* (AUC = P(stable failure has the larger value))")
    for t in TASKS:
        g = df[df.task == t]
        st, un = g[g.stable], g[~g.stable]
        print(t, "| median |g_on| stable", round(st.g_on.median(), 3), "unstable", round(un.g_on.median(), 3),
              "AUC", auc(st.g_on, un.g_on), "| median lambda stable", round(st.lam_on.median(), 3), "unstable",
              round(un.lam_on.median(), 3), "AUC", auc(st.lam_on, un.lam_on))
        for k in (CTRL):
            print("   repaired by", k.replace("ok_fail_", ""), pct(g[k].astype(str).str.lower().eq("true")))
    print("\ntransfer: stable share transferring vs not")
    print(df.groupby(["task", "transfers"])[["stable", "valid", "actionable"]].agg(lambda x: round(100 * x.mean())).to_string())
    print("\nexamples (actionable, largest |g_on|)")
    for t in TASKS:
        e = df[(df.task == t) & df.actionable].sort_values("g_on", ascending=False).head(3)
        print(e[["run", "cls", "truth", "wrong", "q_seed", "q_fail", "g_on", "lam_on", "transfers"]].to_string())


if __name__ == "__main__":
    main()
