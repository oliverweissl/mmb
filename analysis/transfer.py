"""RQ2 transfer figure: share of each model's failures whose failing input also fails on another model.

Reads runs/RQ1/analysis/transfer.csv (study/transfer/transfer.py: every failing input and its seed scored by all three
models). A failure transfers when at least one other model answers the failing input wrongly (tau in the paper);
the darker part of each bar: both other models answer it wrongly.

  PYTHONPATH=analysis python analysis/transfer.py [paper dir]
"""
from __future__ import annotations

import sys
from pathlib import Path

import matplotlib
import texstyle  # noqa: F401
from texstyle import DARK, MID
import numpy as np
import pandas as pd

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

from rq1 import OUT, SUTS, SUT_NAME, TASKS, TASK_NAME  # noqa: E402
from rq2 import CLS, CLS_NAME, CLS_COLOR  # noqa: E402


def per_failure() -> pd.DataFrame:
    df = pd.read_csv(OUT / "transfer.csv")
    o = df[df.source != df.target].assign(flip=lambda d: d.g_fail < 0)
    k = o.groupby(["run", "task", "source", "cls"]).flip.sum().rename("k").reset_index()
    return k.assign(tau=k.k >= 1, both=k.k == 2)


def figure(F: pd.DataFrame):
    fig, axes = plt.subplots(1, 2, figsize=(7.0, 2.3), sharey=True)
    w = 0.26
    for ax, t in zip(axes, TASKS):
        for i, s in enumerate(SUTS):
            for j, c in enumerate(CLS):
                g = F[(F.task == t) & (F.source == s) & (F.cls == c)]
                x = i + (j - 1) * w
                if not len(g):
                    hb, bw = 0.12, w * 0.92                         # no failure of this class: crossed-out empty bar (as Fig. 7)
                    ax.bar(x, hb, bw, color="white", edgecolor=MID, lw=0.5)
                    ax.plot([x - bw / 2, x + bw / 2], [0, hb], color=MID, lw=0.6)
                    ax.plot([x - bw / 2, x + bw / 2], [hb, 0], color=MID, lw=0.6)
                    continue
                ax.bar(x, g.tau.mean(), w * 0.92, color=CLS_COLOR[c], alpha=0.45, lw=0)
                ax.bar(x, g.both.mean(), w * 0.92, color=CLS_COLOR[c], lw=0)
                ax.text(x, g.tau.mean() + 0.01, f"{100 * g.tau.mean():.0f}", ha="center", va="bottom", fontsize=6.5)
        ax.set_xticks(range(len(SUTS)), [SUT_NAME[s] for s in SUTS], fontsize=7.5)
        ax.set_title(TASK_NAME[t], fontsize=9)
        ax.set_ylim(0, 0.8); ax.set_yticks([0, 0.2, 0.4, 0.6, 0.8], ["0", "20", "40", "60", "80"])
        ax.tick_params(labelsize=7.5)
        ax.spines[["top", "right"]].set_visible(False)
        ax.yaxis.grid(True); ax.set_axisbelow(True)
    axes[0].set_ylabel(r"failures that transfer (\%)", fontsize=8)
    axes[0].set_xlabel("model the failure was found on", fontsize=8); axes[1].set_xlabel("model the failure was found on", fontsize=8)
    h = [plt.Rectangle((0, 0), 1, 1, color=CLS_COLOR[c], alpha=0.45, lw=0) for c in CLS]
    h += [plt.Rectangle((0, 0), 1, 1, color=DARK, lw=0), plt.Rectangle((0, 0), 1, 1, color=DARK, alpha=0.45, lw=0)]
    fig.legend(h, [CLS_NAME[c] for c in CLS] + ["both other models fail", "one other model fails"], loc="upper center",
               ncol=5, fontsize=7.5, frameon=False, bbox_to_anchor=(0.5, 1.08), handlelength=1.2, columnspacing=1.0)
    fig.tight_layout()
    return fig


if __name__ == "__main__":
    paper = Path(sys.argv[1]) if len(sys.argv) > 1 else Path("../6af72b4ebb77bd75e414baf7")
    F = per_failure()
    fig = figure(F)
    fig.savefig(paper / "figures" / "rq2_transfer.pdf", bbox_inches="tight")
    fig.savefig(OUT / "rq2_transfer.png", dpi=140, bbox_inches="tight")
    print(F.groupby(["task", "source"])[["tau", "both"]].mean().round(2))
