"""Candidate figure for the paper's Example Results: one full-width row of four panels, one per worked example (E1-E4 in
paper order, analysis/examples.py EXAMPLES without E1b). Each panel: the seed input (codec reconstruction of the seed
image, anchor_recon.png, with the seed question) next to the input that shows the failure: for joint and image-driven
failures the failing input x^- (stage1_on.png with the failing question); for text-driven failures the part attribution
blames, "question alone" = the clean seed image with the failing question (stage2_isolation.json question_txt; its
margin g_txt must be < 0, i.e. confidence in the wrong answer > 0.5, asserted);
changed pixels of the failing image shaded black (|on - seed| > 8 in any channel, as in rq2_witness_pairs; widened only
when they cover at most 10% of the image, so large changes do not hide the image); edits of the question underlined (rq2.marked); answers as badges (grey = correct, red = wrong, red frame
on the wrongly answered input); above the panel its letter (a)-(d) in paper order (no internal codes), the model and task, the failure class (class colour) and the triage
verdict (actionable = valid and stable; fragile = valid, repaired by a control; invalid = the oracle rejects the input).

Writes runs/RQ1/analysis/rq_examples.pdf and .png only (not into the paper).

  PYTHONPATH=. python analysis/examples_fig.py
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import matplotlib
sys.path.insert(0, "analysis")
import texstyle  # noqa: F401,E402
from texstyle import CLASS, INK, MID, frame, tex_escape  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

from examples import EXAMPLES  # noqa: E402
from rq1 import OUT  # noqa: E402
from rq2 import CLS_NAME, _badge, marked  # noqa: E402

SUT_NAME = {"qwen": "Qwen3.5-4B", "internvl": "InternVL3.5-4B", "ministral": "Ministral-3-3B"}
TASK_NAME = {"imagenet": "ImageNet", "pope": "POPE"}
VERDICT = {"E1": "actionable", "E2": "fragile", "E3": "fragile", "E4": "invalid"}   # asserted against the data below


def verdict(valid: bool, stable: bool) -> str:
    return "invalid" if not valid else ("actionable" if stable else "fragile")


def figure():
    from PIL import Image
    from scipy.ndimage import binary_dilation
    from matplotlib.gridspec import GridSpec, GridSpecFromSubplotSpec
    B = lambda x: str(x).lower() == "true"
    f = pd.read_csv(OUT / "failures.csv")
    o = pd.read_csv(OUT / "oracles.csv")[["run", "q_seed", "q_fail"]]
    a = pd.read_csv(OUT / "actionable.csv")[["run", "valid", "stable"]]
    ex = [e for e in EXAMPLES if e[0] in VERDICT]
    fig = plt.figure(figsize=(7.0, 2.35))
    outer = GridSpec(1, 4, figure=fig, wspace=0.12, left=0.005, right=0.995, top=0.80, bottom=0.30)
    for k, (name, task, sut, seed) in enumerate(ex):
        r = f[(f.task == task) & (f.sut == sut) & f.run.str.contains(f"_seed_{seed}_")].iloc[0]
        q = o[o.run == r.run].iloc[0]
        v = a[a.run == r.run].iloc[0]
        ver = verdict(B(v.valid), B(v.stable))
        assert ver == VERDICT[name], (name, ver)
        run = Path(r.run)
        seed_img = np.asarray(Image.open(run / "anchor_recon.png").convert("RGB"))
        text_alone = r.cls == "text"   # the part attribution blames: the clean seed image with the failing question
        if text_alone:
            s2 = json.loads((run / "stage2_isolation.json").read_text())
            q_show = s2["question_txt"]
            c = 1 / (1 + np.exp(s2["g_txt"]))
            assert s2["g_txt"] < 0 and c > 0.5, (name, s2["g_txt"])   # the question alone gives the wrong answer
            print(f"{name}: question alone g {s2['g_txt']:.3f}, confidence in the wrong answer {c:.3f}; "
                  f"question_txt == failing question: {q_show == q.q_fail}")
            fail_img = seed_img
        else:
            q_show = q.q_fail
            fail_img = np.asarray(Image.open(run / "stage1_on.png").convert("RGB"))
        changed = np.abs(fail_img.astype(float) - seed_img.astype(float)).max(2) > 8
        inner = GridSpecFromSubplotSpec(1, 2, subplot_spec=outer[k], wspace=0.05)
        for j, (img, ans, wrong) in enumerate(((seed_img, r.truth, False), (fail_img, r.wrong, True))):
            ax = fig.add_subplot(inner[j]); ax.set_xticks([]); ax.set_yticks([])
            ax.imshow(img)
            if wrong and changed.any():
                m = changed if changed.mean() > 0.10 else binary_dilation(changed, iterations=2)   # widen sparse changes only
                ax.imshow(np.dstack([np.zeros(m.shape)] * 3 + [m * 0.45]))
            frame(ax, wrong)
            _badge(ax, 0.05, 0.89, tex_escape(ans.lower()), wrong, ax.transAxes, size=7)
            ax.set_title("seed" if j == 0 else ("question alone" if text_alone else "failing"), fontsize=7, pad=1.5, color=INK)
            if j == 0:
                x0, y1, y0 = ax.get_position().x0, ax.get_position().y1, ax.get_position().y0
        x1 = outer[k].get_position(fig).x1
        fig.text(x0, y1 + 0.115, r"\textbf{(" + "abcd"[k] + r")}\enspace " + SUT_NAME[sut] + ", " + TASK_NAME[task],
                 ha="left", va="bottom", fontsize=7.5)
        fig.text(x0, y1 + 0.055, r"\textbf{" + CLS_NAME[r.cls] + "}", color=CLASS[r.cls], ha="left", va="bottom", fontsize=7.5)
        fig.text(x1, y1 + 0.055, r"\textit{" + ver + "}", color=INK if ver == "actionable" else MID, ha="right",
                 va="bottom", fontsize=7.5)
        w = (x1 - x0) * 7.0
        fig.text(x0, y0 - 0.03, r"\parbox[t]{" + f"{w:.2f}" + r"in}{\raggedright seed: " + tex_escape(q.q_seed)
                 + r"\\[1pt]failing: " + (marked(q_show, q.q_seed) if q_show != q.q_seed else r"\textit{unchanged}")
                 + "}", ha="left", va="top", fontsize=6.5)
    return fig


def main() -> None:
    fig = figure()
    fig.savefig(OUT / "rq_examples.pdf", bbox_inches="tight")
    fig.savefig(OUT / "rq_examples.png", dpi=200, bbox_inches="tight")
    print(f"-> {OUT / 'rq_examples.pdf'}, {OUT / 'rq_examples.png'}")


if __name__ == "__main__":
    main()
