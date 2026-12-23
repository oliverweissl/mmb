"""Every number of the paper's Example Results subsection (four worked failures), from the RQ1 analysis CSVs and run folders.

Examples (task, model, seed index), as in the paper:
  E1 POPE, Ministral-3-3B, seed 172 (item pope_431): text-driven, valid and stable ("ten nis racket")
  E2 POPE, InternVL3.5-4B, seed 172 (same item): joint, valid but flaky (same question edit)
  E3 ImageNet, Ministral-3-3B, seed 112: image-driven clock -> airplane, valid but flaky
  E4 POPE, Ministral-3-3B, seed 184: text-driven "beq", stable but invalid, fails on both other models

Per example: seed, questions and answers; part-alone confidence in the wrong answer, sigma(-g0 (1 - rm)), and margin
removal rm (stage 2, failures.csv); validity (image oracle on the failing image; question oracle strict / default / lenient
and the one-typo rule of actionable.csv); repairs by the five controls (remedy.csv + triage_more.csv, via review3.table)
and by the two remedies (spelling corrector = text, median filter = image); transfer (transfer.csv, g_fail < 0 on the
other model); strengthening margins g at 1x..2x of the failing input (deep.csv; g > 0 = the true answer is back).

  PYTHONPATH=. python analysis/examples.py
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, "analysis")
import review3  # noqa: E402
from rq1 import OUT  # noqa: E402

EXAMPLES = [("E1", "pope", "ministral", 172), ("E2", "pope", "internvl", 172),
            ("E3", "imagenet", "ministral", 112), ("E4", "pope", "ministral", 184)]
CONTROLS = {"ok_fail_image_noise": "image noise", "ok_fail_image_shift": "one-pixel shift",
            "ok_fail_text_ctrl": "space before ?", "ok_fail_lower_first": "lowercase first letter",
            "ok_fail_double_space": "double space"}
REMEDIES = {"ok_fail_text": "spelling corrector", "ok_fail_image": "median filter", "ok_fail_both": "both remedies"}
SCALES = ["g_x1", "g_x1.1", "g_x1.25", "g_x1.5", "g_x2"]


def conf(g):
    """Confidence in the wrong answer, sigma(-g) (as rq2.confidence)."""
    return 1 / (1 + np.exp(np.asarray(g, float)))


def b(x) -> bool | None:
    return None if pd.isna(x) else str(x).lower() == "true"


def main() -> None:
    f = pd.read_csv(OUT / "failures.csv")
    o = pd.read_csv(OUT / "oracles.csv")
    a = pd.read_csv(OUT / "actionable.csv")
    rem = pd.read_csv(OUT / "remedy.csv")
    deep = pd.read_csv(OUT / "deep.csv")
    tr = pd.read_csv(OUT / "transfer.csv")
    tri = review3.table()
    for name, task, sut, seed in EXAMPLES:
        sel = f[(f.task == task) & (f.sut == sut) & f.run.str.contains(f"_seed_{seed}_")]
        if len(sel) != 1:
            print(f"{name}: {len(sel)} matching failures, expected 1"); continue
        r = sel.iloc[0]; run = r.run
        oo, aa, dd = o[o.run == run].iloc[0], a[a.run == run].iloc[0], deep[deep.run == run].iloc[0]
        rr, tt = rem[rem.run == run].iloc[0], tri[tri.run == run].iloc[0]
        print(f"=== {name}  {task} {sut} seed {seed}  item {r['item']}  class {r.cls}\n    run {run}")
        print(f"  truth {r.truth!r} -> wrong answer {r.wrong!r}; generated answer agrees with scored: {b(tt.agree_fail)}")
        print(f"  seed question:    {oo.q_seed!r}\n  failing question: {oo.q_fail!r}\n  normalized:       {oo.qn_fail!r}"
              f"\n  question witness: {oo.q_wit!r}")
        print(f"  seed confidence in wrong answer {conf(r.g0):.4f} (g0 {r.g0:.3f})")
        print(f"  image part alone: confidence {conf(r.g0 * (1 - r.rm_img)):.4f}, margin removed {r.rm_img:.3f}")
        print(f"  question part alone: confidence {conf(r.g0 * (1 - r.rm_txt)):.4f}, margin removed {r.rm_txt:.3f}")
        print(f"  validity: image oracle keeps truth (fail) {b(oo.img_fail_top1)}; question oracle strict "
              f"{b(oo.qn_fail_ok_strict)}, default {b(oo.qn_fail_ok)}, lenient {b(oo.qn_fail_ok_lenient)}, one-typo rule "
              f"{b(aa.qn_fail_ok3)}; valid {b(aa.valid)}, valid (one-typo) {b(aa.valid3)}")
        reps = {v: b(tt[k]) for k, v in CONTROLS.items()}
        print(f"  controls repair: {reps} -> {sum(bool(x) for x in reps.values())} of 5; stable {b(tt.stable5)}")
        print(f"  remedies repair: {({v: b(rr[k]) for k, v in REMEDIES.items()})}")
        t = tr[(tr.run == run) & (tr.target != tr.source)]
        print(f"  transfer: {({x.target: f'g {x.g_fail:.3f} ans {x.ans_fail}' for x in t.itertuples()})} -> "
              f"fails on {int((t.g_fail < 0).sum())} of 2 other models")
        print(f"  strengthening g (g > 0: true answer back): " + ", ".join(f"{c[3:]}x {dd[c]:.3f}" for c in SCALES)
              + f"; reaches g <= -1: {b(dd.reached)}" + ("" if pd.isna(dd.g_deep) else f" (g {dd.g_deep:.3f})"))
        print(f"  actionable {b(aa.actionable)}")


if __name__ == "__main__":
    main()
