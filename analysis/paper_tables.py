"""Paper tables and figures that replace the per-metric tables (one table or figure per RQ).

    python analysis/paper_tables.py <paper_dir>

Writes <paper>/tables/rq1.tex (RQ1: one table, layout: model rotated over its task rows,
direction arrows, best value per task block in bold) and <paper>/figures/rq3_triage.pdf (RQ3: share of
failures that are actionable / valid but flaky / stable but invalid / neither, per task, class and model).
Inputs: runs/RQ1/analysis/{boundary,efficiency,actionable,oracles}.csv.
"""
from __future__ import annotations
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import texstyle as ts  # noqa: E402
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

A = Path(__file__).resolve().parent.parent / "runs/RQ1/analysis"
TASKS = ["imagenet", "pope"]
TASK_NAME = {"imagenet": "ImageNet", "pope": "POPE"}
SUTS = ["qwen", "internvl", "ministral"]
SUT_NAME = {"qwen": "Qwen3.5-4B", "internvl": "InternVL3.5-4B", "ministral": "Ministral-3-3B"}
SPLIT = {"qwen": r"Qwen\\3.5-4B", "internvl": r"InternVL\\3.5-4B", "ministral": r"Ministral\\3-3B"}  # rotated over two rows
CLS = ["image", "text", "joint"]
CLS_NAME = {"image": "image-driven", "text": "text-driven", "joint": "joint"}
MIN_N = 10   # classes with fewer failures per model are not plotted


def rq1_tex() -> str:
    B = pd.read_csv(A / "boundary.csv")
    E = pd.read_csv(A / "efficiency.csv")
    D = B.merge(E[["task", "sut", "first_failure_eval", "runtime_s"]], on=["task", "sut"])
    G = pd.read_csv(A / "generation.csv").groupby(["task", "source"]).agree_fail.mean().rename("gen_agree").reset_index()
    D = D.merge(G.rename(columns={"source": "sut"}), on=["task", "sut"])   # greedy generated answer == scored answer
    # column: (value fn, format, direction +1 higher better / -1 lower better / 0 none)
    cols = [
        (lambda r: 100 * r.asr, "{:.0f}", +1),
        (lambda r: 100 * r.asr_image, "{:.0f}", 0),
        (lambda r: 100 * r.asr_text, "{:.0f}", 0),
        (lambda r: 100 * r.asr_joint, "{:.0f}", 0),
        (lambda r: r.first_failure_eval, "{:.0f}", -1),
        (lambda r: r.runtime_s / 60, "{:.1f}", -1),
        (lambda r: r.msssim_recon, "{:.2f}", +1),
        (lambda r: r.chrf_seed, "{:.2f}", +1),
        (lambda r: r.lev_seed, "{:.0f}", -1),
        (lambda r: r.g_on, "{:.2f}", -1),
        (lambda r: 100 * r.gen_agree, "{:.0f}", +1),
    ]
    L = [r"\begin{tabular*}{\linewidth}{@{\extracolsep{\fill}}cl" + "r" * len(cols) + r"@{}}", r"\toprule",
         r" & & \multicolumn{4}{c}{Failure rate (\%)} & \multicolumn{2}{c}{Cost} & \multicolumn{3}{c}{Closeness to seed} & Boundary & Gen.\\",
         r"\cmidrule(lr){3-6}\cmidrule(lr){7-8}\cmidrule(lr){9-11}\cmidrule(lr){12-12}\cmidrule(l){13-13}",
         r"Model & Task & all$\uparrow$ & image & text & joint & calls$\downarrow$ & min$\downarrow$ & "
         r"MS-SSIM$\uparrow$ & chrF++$\uparrow$ & chars$\downarrow$ & $|g(x^-)|\downarrow$ & agree$\uparrow$\\", r"\midrule"]
    best = {}
    for t in TASKS:   # bold: best value per column within a task (comparison group = the three models on one task)
        sub = D[D.task == t]
        for j, (f, fmt, d) in enumerate(cols):
            if d:
                v = [float(fmt.format(f(r))) for r in sub.itertuples()]
                best[(t, j)] = max(v) if d > 0 else min(v)
    for k, s in enumerate(SUTS):
        for i, t in enumerate(TASKS):
            r = next(D[(D.task == t) & (D.sut == s)].itertuples())
            cells = []
            for j, (f, fmt, d) in enumerate(cols):
                txt = fmt.format(f(r))
                cells.append(r"\textbf{" + txt + "}" if d and float(txt) == best[(t, j)] else txt)
            head = (r"\multirow{2}{*}{\rotatebox[origin=c]{90}{\tiny\shortstack{" + SPLIT[s] + "}}}") if i == 0 else ""
            L.append(f"{head} & {TASK_NAME[t]} & " + " & ".join(cells) + r"\\")
        if k < len(SUTS) - 1:
            L.append(r"\midrule")
    return "\n".join(L + [r"\bottomrule", r"\end{tabular*}"]) + "\n"


def rq3_figure(out: Path) -> None:
    a = pd.read_csv(A / "actionable.csv")
    o = pd.read_csv(A / "oracles.csv")[["run", "img_seed_top1"]]
    d = a.merge(o, on="run")
    d = d[d.img_seed_top1.astype(bool)]          # oracle right on the seed: its verdict on x- is meaningful
    s5 = pd.read_csv(A / "triage_more.csv")[["run", "stable5"]]   # stability over all five controls (2 image, 3 question)
    d = d.drop(columns="stable").merge(s5.rename(columns={"stable5": "stable"}), on="run", validate="1:1")
    d["stable"] = d.stable.astype(str).str.lower().isin(["true", "1", "1.0"])
    v, s = d.valid.astype(bool), d.stable.astype(bool)
    d = d.assign(seg_act=v & s, seg_flaky=v & ~s, seg_invalid=~v & s, seg_none=~v & ~s)
    SEG = [("seg_act", "actionable", ts.INK, None), ("seg_flaky", "valid, flaky", ts.MID, None),
           ("seg_invalid", "stable, invalid", "white", "////"), ("seg_none", "invalid, flaky", "white", None)]
    fig, axes = plt.subplots(1, 2, figsize=(5.4, 2.1), sharey=False, gridspec_kw=dict(wspace=0.45))
    for ax, t in zip(axes, TASKS):
        rows, labels, groups = [], [], []
        for c in CLS:
            for s_ in SUTS:
                g = d[(d.task == t) & (d.cls == c) & (d.sut == s_)]
                if not len(d[(d.task == t) & (d.cls == c)]):
                    continue                                   # class never occurs on this task
                rows.append([100 * g[k].mean() if len(g) else 0.0 for k, *_ in SEG] + [len(g)])
                labels.append(SUT_NAME[s_]); groups.append(c)
        y = np.arange(len(rows))[::-1].astype(float)
        # gap between class groups
        off, prev = 0.0, None
        for i, c in enumerate(groups):
            if prev is not None and c != prev:
                off += 1.0
            y[i] = -(i + off); prev = c
        left = np.zeros(len(rows))
        for j, (k, name, fc, hatch) in enumerate(SEG):
            w = np.array([r[j] for r in rows])
            ax.barh(y, w, left=left, height=0.78, color=fc, edgecolor=ts.INK, linewidth=0.4, hatch=hatch,
                    label=name if t == TASKS[0] else None)
            left += w
        for yi, r in zip(y, rows):
            n = r[-1]
            if n == 0:                                         # no failure of this class for this model: crossed-out empty bar
                ax.add_patch(plt.Rectangle((0, yi - 0.39), 100, 0.78, fc="white", ec=ts.INK, lw=0.4))
                ax.plot([0, 100], [yi - 0.39, yi + 0.39], color=ts.MID, lw=0.6)
                ax.plot([0, 100], [yi + 0.39, yi - 0.39], color=ts.MID, lw=0.6)
            else:                                              # actionable share, right of the bar, no background
                ax.text(101.5, yi, f"{r[0]:.0f}", va="center", ha="left", fontsize=6.5, color=ts.INK)
        ax.set_yticks(y, labels, fontsize=6.5)
        for c in dict.fromkeys(groups):   # group heading above the first bar of each class
            top = max(yi for yi, g in zip(y, groups) if g == c)
            ax.text(0, top + 0.62, CLS_NAME[c], ha="left", va="bottom", fontsize=6.5, color=ts.CLASS[c])
        ax.set_ylim(min(y) - 0.6, max(y) + 1.25)
        ax.set_xlim(0, 100); ax.set_xticks([0, 50, 100]); ax.set_xlabel(r"share of failures (\%)")
        ax.set_title(TASK_NAME[t], fontsize=8, pad=3)
        ax.tick_params(axis="y", length=0); ax.spines["left"].set_visible(False)
    fig.legend(loc="lower center", ncol=4, bbox_to_anchor=(0.55, 0.97), handlelength=1.2, columnspacing=1.0)
    fig.savefig(out, bbox_inches="tight")


def main(paper: Path) -> None:
    (paper / "tables/rq1.tex").write_text(rq1_tex())
    rq3_figure(paper / "figures/rq3_triage.pdf")
    print("wrote tables/rq1.tex, figures/rq3_triage.pdf")


if __name__ == "__main__":
    main(Path(sys.argv[1]))
