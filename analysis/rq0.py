"""RQ0 figure: realism against effectiveness per tested weight (image-only, text-only) and the balance matrix over
all (w_img, w_txt) pairs.

  eff        = sigma(-g_min): the model's two-way preference for the strongest wrong answer at the run's closest approach
               (0: still sure of the truth, 0.5: decision boundary, > 0.5: flipped)
  real_img   = OpenCLIP bigG cosine of the closest-approach image to the seed; real_txt = chrF++ against the seed question
  rank realism: each channel's realism as its percentile rank among all runs of that channel (comparable across channels)
  balanced   = Bayesian Wilcoxon signed-rank BF01 > 3 on eff (paired over task x model x input); BF01 on rank realism
               is computed too but not used
  score      = balance score: mean of the four per-pair means eff_img, eff_txt, rank real_img, rank real_txt (0..1)

  PYTHONPATH=. python analysis/rq0.py [paper dir]   # writes <paper>/figures/rq0.pdf; BF01 cache runs/RQ0_ANALYSIS/bf01.csv
"""
from __future__ import annotations

import glob
import re
import sys
from multiprocessing import Pool
from pathlib import Path

import matplotlib
import texstyle  # noqa: F401  (LaTeX text in all figures)
import numpy as np
import pandas as pd

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from scipy import stats  # noqa: E402

RUNS = Path("runs")
IMAGE_ROOT, TEXT_ROOT = RUNS / "RQ0_CELLSNAP", RUNS / "RQ0_ORTHO"  # image-only search (cellrand + snap), text-only (MoST)
CACHE = RUNS / "RQ0_ANALYSIS" / "bf01.csv"
KEY = ["task", "sut", "input"]

# --- Bayesian Wilcoxon signed-rank test (van Doorn, Ly, Marsman & Wagenmakers 2020) --------------------------------
# Port of JASP's implementation (jasp-stats/jaspTTests, R/ttestbayesianpairedsamples.R: .signRankGibbsSampler,
# .sampleGibbsOneSampleWilcoxon; R/ttestbayesianindependentsamples.R: .truncNormSample, .upperLowerTruncation,
# .computeBayesFactorWilcoxon), with JASP's defaults (Cauchy prior width 1/sqrt(2), 1000 samples x 5 chains, no burn-in).
# Only difference: the posterior density at 0 (Savage-Dickey) is a Gaussian KDE instead of R's logspline.
BF_MIN = 3.0  # BF01 > 3: at least moderate evidence that image and text are equally effective (Jeffreys)


def _gibbs_delta(d, rng, n_iter=10, rscale=1 / np.sqrt(2)):
    ybar, n, s2 = d.mean(), len(d), 1.0
    g = ybar ** 2 / s2 + 1
    for _ in range(n_iter):
        mu = rng.normal(n * ybar / (n + 1 / g), np.sqrt(s2 / (n + 1 / g)))
        g = 1 / rng.gamma(1.0, 1 / ((mu ** 2 + s2 * rscale ** 2) / (2 * s2)))  # R: rgamma(1, shape 1, rate)
    return mu / np.sqrt(s2)


def signrank_samples(x, y, n_samples=1000, n_chains=5, rscale=1 / np.sqrt(2), seed=0):
    """Posterior samples of the effect size delta and R-hat (JASP .signRankGibbsSampler)."""
    from scipy.special import ndtr, ndtri  # norm.cdf/ppf with sd 1; the scipy.stats wrappers segfaulted here (scipy bug)
    from scipy.stats import rankdata
    rng = np.random.default_rng(seed)
    diff = np.asarray(x, float) - np.asarray(y, float)
    n, sign = len(diff), np.sign(diff)
    rank = rankdata(np.abs(diff))
    absd = np.abs(np.sort(np.abs(rng.normal(size=n)))[(rank - 1).astype(int)])
    old, chains = 0.0, []
    for _ in range(n_chains):
        out = np.empty(n_samples)
        for j in range(n_samples):
            for i in rng.permutation(n):
                r = rank[i]
                lo = 0.0 if r == rank.min() else absd[rank < r].max()
                hi = np.inf if r == rank.max() else absd[rank > r].min()
                m = abs(old)
                a, b = ndtr(lo - m), ndtr(hi - m)
                absd[i] = m + ndtri(rng.uniform(a, b))
            ds = absd * sign
            z = sign == 0
            if z.any():
                ds[z] = absd[z] * rng.choice([-1, 1], z.sum())
            absd = np.abs(ds)
            out[j] = old = _gibbs_delta(ds, rng, rscale=rscale)
        chains.append(out)
    M = np.column_stack(chains)
    B = n_samples / (n_chains - 1) * ((M.mean(0) - M.mean()) ** 2).sum()
    W = M.var(0, ddof=1).mean()
    rhat = np.sqrt(((n_samples - 1) / n_samples * W + B / n_samples) / W)
    return M.ravel(), rhat


def bf01_signrank(x, y, rscale=1 / np.sqrt(2), seed=0) -> tuple[float, float, float]:
    """BF01 (evidence for no difference) of the paired Bayesian Wilcoxon test, posterior median of delta, R-hat."""
    from scipy.stats import cauchy, gaussian_kde
    s, rhat = signrank_samples(x, y, rscale=rscale, seed=seed)
    bf10 = cauchy.pdf(0, scale=rscale) / gaussian_kde(s)(0)[0]
    return float(1 / bf10), float(np.median(s)), float(rhat)



def load(root: Path, channel: str) -> pd.DataFrame:
    """One row per run of the channel and tested weight; k = the binary-search step that first tested the weight."""
    fs = glob.glob(str(root / "step*" / "runs.csv"))
    d = pd.concat([pd.read_csv(f).assign(k=int(re.search(r"step(\d+)", f).group(1))) for f in fs], ignore_index=True)
    d = d[d.channel == channel].sort_values("k").drop_duplicates(KEY + ["weight"]).copy()
    d["eff"] = 1 / (1 + np.exp(d.g_min))
    d["real_rank"] = stats.rankdata(d.real) / len(d)
    order = d.groupby("weight").k.min().sort_values()
    d["step"] = d.weight.map({w: i for i, w in enumerate(order.index)})
    d.attrs["order"] = list(order.index)
    return d


def _bf(args):
    wi, wt, a, b = args
    return wi, wt, bf01_signrank(a, b)[0]


def pairs(im: pd.DataFrame, tx: pd.DataFrame) -> pd.DataFrame:
    """Every (w_img, w_txt): BF01 on eff and on rank realism (cached), the four means and the score."""
    C = pd.read_csv(CACHE) if CACHE.exists() else pd.DataFrame(columns=["w_img", "w_txt", "measure", "bf01"])
    rows, todo = [], []
    for wi in im.attrs["order"]:
        A = im[im.weight == wi].set_index(KEY)
        for wt in tx.attrs["order"]:
            B = tx[tx.weight == wt].set_index(KEY)
            j = A.index.intersection(B.index)
            rows.append(dict(w_img=wi, w_txt=wt, n=len(j), eff_img=A.eff[j].mean(), eff_txt=B.eff[j].mean(),
                             real_img=A.real_rank[j].mean(), real_txt=B.real_rank[j].mean()))
            for m, col in (("eff", "eff"), ("real", "real_rank")):
                if not ((C.w_img == wi) & (C.w_txt == wt) & (C.measure == m)).any():
                    todo.append(((wi, wt, m), A[col][j].to_numpy(), B[col][j].to_numpy()))
    if todo:
        with Pool(8) as p:
            res = p.map(_bf, [(k, None, a, b) for k, a, b in todo])
        new = pd.DataFrame([dict(w_img=k[0], w_txt=k[1], measure=k[2], bf01=bf) for k, _, bf in res])
        C = pd.concat([C, new], ignore_index=True)
        CACHE.parent.mkdir(parents=True, exist_ok=True)
        C.to_csv(CACHE, index=False)
    T = pd.DataFrame(rows)
    bf = C.pivot_table(index=["w_img", "w_txt"], columns="measure", values="bf01").add_prefix("bf01_").reset_index()
    T = T.merge(bf, on=["w_img", "w_txt"])
    T["balanced"] = T.bf01_eff > BF_MIN  # balance on effectiveness only (authors, 2026-12-11); BF01 on realism kept in pairs.csv
    T["score"] = T[["eff_img", "eff_txt", "real_img", "real_txt"]].mean(axis=1)
    return T


# colour by weight on one scale for both channels (w in [1, 5]): brighter = lower weight, darker = higher weight
W_RANGE = (1.0, 5.0)


def weight_colour(w: float):
    t = (w - W_RANGE[0]) / (W_RANGE[1] - W_RANGE[0])
    return plt.get_cmap("viridis")(0.9 - 0.85 * t)


def _box(v: pd.Series) -> tuple[float, float, float, float, float]:
    """Tukey box statistics: lower whisker, Q1, median, Q3, upper whisker (most extreme run within 1.5 IQR)."""
    q1, med, q3 = v.quantile([.25, .5, .75])
    iqr = q3 - q1
    lo, hi = v[v >= q1 - 1.5 * iqr].min(), v[v <= q3 + 1.5 * iqr].max()
    return lo, q1, med, q3, hi


def _panel(ax, d: pd.DataFrame, ylabel: str, title: str, sel: float | None = None):
    """Per tested weight a box-plot cross centred at the medians: thick bars = interquartile range of eff
    (horizontal) and of realism (vertical), thin lines = whiskers (1.5 IQR)."""
    handles = []
    for w, g in sorted(d.groupby("weight"), key=lambda t: t[1].step.iloc[0]):
        c = weight_colour(w)
        on = sel is None or w == sel   # the weight of the selected pair is highlighted, the others are faded
        a, z = (0.9, 5) if on else (0.3, 2)
        xl, x1, xm, x3, xh = _box(g.eff)
        yl, y1, ym, y3, yh = _box(g.real)
        if sel is not None and on:      # black halo under the selected cross
            for xs, ys, lw in (([xl, xh], [ym, ym], 2.6), ([xm, xm], [yl, yh], 2.6), ([x1, x3], [ym, ym], 7.5),
                               ([xm, xm], [y1, y3], 7.5)):
                ax.plot(xs, ys, color="black", lw=lw, solid_capstyle="butt", zorder=z - 1)
        ax.plot([xl, xh], [ym, ym], color=c, lw=0.9, alpha=a, solid_capstyle="butt", zorder=z)
        ax.plot([xm, xm], [yl, yh], color=c, lw=0.9, alpha=a, solid_capstyle="butt", zorder=z)
        ax.plot([x1, x3], [ym, ym], color=c, lw=4.5, alpha=a, solid_capstyle="butt", zorder=z)
        ax.plot([xm, xm], [y1, y3], color=c, lw=4.5, alpha=a, solid_capstyle="butt", zorder=z)
        for x, y in ((xl, ym), (xh, ym)):
            ax.plot([x, x], [y - 0.006, y + 0.006], color=c, lw=0.9, alpha=a, zorder=z)
        for x, y in ((xm, yl), (xm, yh)):
            ax.plot([x - 0.008, x + 0.008], [y, y], color=c, lw=0.9, alpha=a, zorder=z)
        handles.append(plt.Line2D([], [], color=c, lw=6, alpha=a, label=f"{w:g}" + (" (selected)" if sel is not None and on else "")))
    ax.axvline(0.5, ls="--", color="0.5", lw=0.7)
    ax.set_xlim(0, 1)
    ax.set_ylim(max(0.0, d.real.min() - .03), 1.0)
    ax.set_xlabel(r"Effectiveness $\uparrow$")
    ax.set_ylabel(ylabel + r" $\uparrow$")
    ax.spines[["top", "right"]].set_visible(False)
    ax.set_box_aspect(1)
    n, nc = len(handles), 5  # matplotlib fills legend columns first: reorder so the entries read left to right
    rows = -(-n // nc)
    handles = [handles[r * nc + c] for c in range(nc) for r in range(rows) if r * nc + c < n]
    ax.legend(handles=handles, title=f"{title}: $w$ in search order", title_fontsize=8, fontsize=7, ncol=5,
              loc="lower center", bbox_to_anchor=(0.5, 1.01), frameon=False, handlelength=1.2, columnspacing=0.8)


def figure(im: pd.DataFrame, tx: pd.DataFrame, T: pd.DataFrame):
    fig = plt.figure(figsize=(13, 4.8))
    gs = fig.add_gridspec(1, 3, width_ratios=[1, 1, 1.1], wspace=0.3)
    best = T[T.balanced].sort_values("score").iloc[-1] if T.balanced.any() else None
    _panel(fig.add_subplot(gs[0]), im, r"$\mathrm{real}_\mathrm{img}$", "image", None if best is None else best.w_img)
    _panel(fig.add_subplot(gs[1]), tx, r"$\mathrm{real}_\mathrm{txt}$", "question", None if best is None else best.w_txt)
    ax = fig.add_subplot(gs[2])
    wi, wt = im.attrs["order"], tx.attrs["order"]
    S = T.pivot(index="w_txt", columns="w_img", values="score").loc[wt, wi].to_numpy()
    B = T.pivot(index="w_txt", columns="w_img", values="balanced").loc[wt, wi].to_numpy().astype(bool)
    h = ax.imshow(np.where(B, S, np.nan), cmap="coolwarm", origin="lower", aspect="auto")  # unbalanced: no colour
    best = T[T.balanced].sort_values("score").iloc[-1] if T.balanced.any() else None
    for a in range(len(wi)):
        for b in range(len(wt)):
            if B[b, a]:
                ax.text(a, b, f"{S[b, a]:.2f}", ha="center", va="center", fontsize=6.5)
            else:
                ax.add_patch(plt.Rectangle((a - .5, b - .5), 1, 1, facecolor="white", hatch="////", lw=0,
                                           edgecolor="0.6"))
    if best is not None:
        a, b = wi.index(best.w_img), wt.index(best.w_txt)
        ax.add_patch(plt.Rectangle((a - .5, b - .5), 1, 1, fill=False, lw=2, color="black"))
    ax.set_xticks(range(len(wi)), [f"{w:g}" for w in wi], fontsize=7)
    ax.set_yticks(range(len(wt)), [f"{w:g}" for w in wt], fontsize=7)
    ax.set_xlabel(r"$w_\mathrm{img}$ (search order)")
    ax.set_ylabel(r"$w_\mathrm{txt}$ (search order)")
    ax.set_title(r"balance score $\uparrow$", fontsize=9)
    ax.set_box_aspect(1)
    fig.colorbar(h, ax=ax, fraction=0.046, pad=0.03)
    return fig, best


def main(paper: Path) -> None:
    im, tx = load(IMAGE_ROOT, "image"), load(TEXT_ROOT, "text")
    T = pairs(im, tx)
    fig, best = figure(im, tx, T)
    (paper / "figures").mkdir(parents=True, exist_ok=True)
    fig.savefig(paper / "figures" / "rq0.pdf", bbox_inches="tight")
    fig.savefig(CACHE.parent / "rq0.png", dpi=130, bbox_inches="tight")
    T.to_csv(CACHE.parent / "pairs.csv", index=False)
    print(T.sort_values("score", ascending=False).round(3).to_string(index=False))
    print("balanced:", int(T.balanced.sum()), "of", len(T), "| highest score among balanced:",
          None if best is None else (best.w_img, best.w_txt, round(best.score, 3)))


if __name__ == "__main__":
    main(Path(sys.argv[1]) if len(sys.argv) > 1 else Path("../6af72b4ebb77bd75e414baf7"))
