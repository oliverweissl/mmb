"""RQ0 figure: realism against effectiveness per tested weight (image-only, text-only) and the balance matrix over
all (w_img, w_txt) pairs.

  eff        = sigma(-g_min): the model's two-way preference for the strongest wrong answer at the run's closest approach
               (0: still sure of the truth, 0.5: decision boundary, > 0.5: flipped); axes of the two left panels only
  drop       = 1 - g_min / g_0: relative margin drop at the closest approach (0: seed, >= 1: flipped); used to select
  real_img   = OpenCLIP bigG cosine of the closest-approach image to the seed; real_txt = chrF++ against the seed question
Selection rule: the one that fixed the weights of RQ1-RQ3 on 2026-12-04, before those runs (rq0_aux.combinations and
rq0_aux.select in study/rq0/rq0_aux.py at commit 62748e8; paper commit 82283c0):
  balanced   = Bayesian Wilcoxon signed-rank BF01 > 3 on drop (paired over task x model x input)
  front      = balanced pairs on the Pareto front of four medians: drop (capped at 1) and realism of both channels
  score      = geometric mean of the pair's mean median drop (capped at 1) and mean median realism, each min-max
               normalised over all pairs
  selected   = the front pair with the highest score

  PYTHONPATH=. python analysis/rq0.py [out dir]   # writes <out>/figures/rq0.pdf (default runs/RQ0_ANALYSIS; pass the
                                                  # paper dir to export); BF01 cache runs/RQ0_ANALYSIS/bf01.csv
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
    d = d[d.channel == channel].sort_values("k", kind="stable").drop_duplicates(KEY + ["weight"]).copy()
    d["eff"] = 1 / (1 + np.exp(d.g_min))
    d["drop"] = 1 - d.g_min / d.g0
    order = d.groupby("weight").k.min().sort_values()
    d["step"] = d.weight.map({w: i for i, w in enumerate(order.index)})
    d.attrs["order"] = list(order.index)
    return d


def _bf(args):
    wi, wt, a, b = args
    return wi, wt, bf01_signrank(a, b)[0]


def pairs(im: pd.DataFrame, tx: pd.DataFrame) -> pd.DataFrame:
    """Every (w_img, w_txt): BF01 on drop (cached), the four medians, the Pareto front and the score."""
    C = pd.read_csv(CACHE) if CACHE.exists() else pd.DataFrame(columns=["w_img", "w_txt", "measure", "bf01"])
    rows, todo = [], []
    for wi in im.attrs["order"]:
        A = im[im.weight == wi].set_index(KEY)
        for wt in tx.attrs["order"]:
            B = tx[tx.weight == wt].set_index(KEY)
            j = A.index.intersection(B.index)
            rows.append(dict(w_img=wi, w_txt=wt, n=len(j), drop_img=A["drop"][j].median(), drop_txt=B["drop"][j].median(),
                             real_img=A.real[j].median(), real_txt=B.real[j].median()))
            if not ((C.w_img == wi) & (C.w_txt == wt) & (C.measure == "drop")).any():
                todo.append(((wi, wt, "drop"), A["drop"][j].to_numpy(), B["drop"][j].to_numpy()))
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
    T["balanced"] = T.bf01_drop > BF_MIN
    obj = np.column_stack([T.drop_img.clip(upper=1), T.drop_txt.clip(upper=1), T.real_img, T.real_txt])
    bal = T.balanced.to_numpy()
    T["front"] = [bool(bal[i]) and not ((obj[bal] >= obj[i]).all(1) & (obj[bal] > obj[i]).any(1)).any()
                  for i in range(len(T))]
    nrm = lambda s: (s - s.min()) / (s.max() - s.min())
    T["score"] = np.sqrt(nrm(T[["drop_img", "drop_txt"]].mean(axis=1).clip(upper=1))
                         * nrm(T[["real_img", "real_txt"]].mean(axis=1)))
    return T


def select(T: pd.DataFrame) -> pd.Series | None:
    """The selected pair: the highest score on the Pareto front of the balanced pairs."""
    return T[T.front].sort_values("score").iloc[-1] if T.front.any() else None


# every tested weight in grey, the weight of the selected pair in the colour of its modality (texstyle.CLASS)
from texstyle import CLASS, INK, MID, LIGHT, HEAT  # noqa: E402


def _box(v: pd.Series) -> tuple[float, float, float, float, float]:
    """Tukey box statistics: lower whisker, Q1, median, Q3, upper whisker (most extreme run within 1.5 IQR)."""
    q1, med, q3 = v.quantile([.25, .5, .75])
    iqr = q3 - q1
    lo, hi = v[v >= q1 - 1.5 * iqr].min(), v[v <= q3 + 1.5 * iqr].max()
    return lo, q1, med, q3, hi


def _panel(ax, d: pd.DataFrame, ylabel: str, title: str, sel: float | None = None, colour: str = INK):
    """Per tested weight a box-plot cross centred at the medians: thick bars = interquartile range of eff
    (horizontal) and of realism (vertical), thin lines = whiskers (1.5 IQR)."""
    handles, labels = [], []
    for w, g in sorted(d.groupby("weight"), key=lambda t: t[1].step.iloc[0]):
        on = sel is not None and w == sel   # the weight of the selected pair in colour, the others in grey
        c, a, z = (colour, 1.0, 5) if on else (MID, 0.45, 2)
        xl, x1, xm, x3, xh = _box(g.eff)
        yl, y1, ym, y3, yh = _box(g.real)
        ax.plot([xl, xh], [ym, ym], color=c, lw=0.9, alpha=a, solid_capstyle="butt", zorder=z)
        ax.plot([xm, xm], [yl, yh], color=c, lw=0.9, alpha=a, solid_capstyle="butt", zorder=z)
        ax.plot([x1, x3], [ym, ym], color=c, lw=3.2, alpha=a, solid_capstyle="butt", zorder=z)
        ax.plot([xm, xm], [y1, y3], color=c, lw=3.2, alpha=a, solid_capstyle="butt", zorder=z)
        labels.append((not on, w, xm, ym, c, z))
        for x, y in ((xl, ym), (xh, ym)):
            ax.plot([x, x], [y - 0.006, y + 0.006], color=c, lw=0.9, alpha=a, zorder=z)
        for x, y in ((xm, yl), (xm, yh)):
            ax.plot([x - 0.008, x + 0.008], [y, y], color=c, lw=0.9, alpha=a, zorder=z)
    ax.axvline(0.5, ls="--", color=MID, lw=0.7)
    ax.set_xlim(0, 1)
    ax.set_ylim(max(0.0, d.real.min() - .03), 1.0)
    # weight labels without overlap: the selected weight first, then every other weight whose label would not touch
    # an already placed one (in axes fractions); unlabelled crosses stay grey
    y0, y1_ = ax.get_ylim()
    placed = []
    for grey, w, xm, ym, c, z in sorted(labels, key=lambda t: t[0]):
        fx, fy = xm, (ym - y0) / (y1_ - y0)
        if any(abs(fx - px) < 0.12 and abs(fy - py) < 0.07 for px, py in placed):
            continue
        placed.append((fx, fy))
        ax.annotate(f"{w:g}", (xm, ym), xytext=(3, 2), textcoords="offset points", fontsize=5.5 if grey else 6.5,
                    color=MID if grey else c, zorder=z + 1, fontweight="normal" if grey else "bold")
    ax.set_xlabel(r"Effectiveness $\uparrow$")
    ax.set_ylabel(ylabel + r" $\uparrow$")
    ax.spines[["top", "right"]].set_visible(False)
    ax.set_box_aspect(1)
    ax.set_title(title + r": tested weights $w$", fontsize=9)


def figure(im: pd.DataFrame, tx: pd.DataFrame, T: pd.DataFrame):
    fig = plt.figure(figsize=(7.0, 2.6))
    gs = fig.add_gridspec(1, 3, width_ratios=[1, 1, 1.1], wspace=0.45)
    best = select(T)
    _panel(fig.add_subplot(gs[0]), im, r"$\mathrm{real}_\mathrm{img}$", "image", None if best is None else best.w_img, CLASS["image"])
    _panel(fig.add_subplot(gs[1]), tx, r"$\mathrm{real}_\mathrm{txt}$", "question", None if best is None else best.w_txt, CLASS["text"])
    ax = fig.add_subplot(gs[2])
    wi, wt = im.attrs["order"], tx.attrs["order"]
    S = T.pivot(index="w_txt", columns="w_img", values="score").loc[wt, wi].to_numpy()
    B = T.pivot(index="w_txt", columns="w_img", values="balanced").loc[wt, wi].to_numpy().astype(bool)
    h = ax.imshow(np.where(B, S, np.nan), cmap=HEAT, origin="lower", aspect="auto")  # unbalanced: no colour
    for a in range(len(wi)):
        for b in range(len(wt)):
            if B[b, a]:
                ax.text(a, b, f"{S[b, a]:.2f}", ha="center", va="center", fontsize=5.5)
            else:
                ax.add_patch(plt.Rectangle((a - .5, b - .5), 1, 1, facecolor="white", hatch="////", lw=0,
                                           edgecolor=LIGHT))
    if best is not None:
        a, b = wi.index(best.w_img), wt.index(best.w_txt)
        ax.add_patch(plt.Rectangle((a - .5, b - .5), 1, 1, fill=False, lw=1.6, color=INK))
    ax.set_xticks(range(len(wi)), [f"{w:g}" for w in wi], fontsize=6, rotation=90)
    ax.set_yticks(range(len(wt)), [f"{w:g}" for w in wt], fontsize=6)
    ax.set_xlabel(r"$w_\mathrm{img}$ (search order)")
    ax.set_ylabel(r"$w_\mathrm{txt}$ (search order)")
    ax.set_title(r"balance score $\uparrow$", fontsize=9)
    ax.set_box_aspect(1)
    cb = fig.colorbar(h, ax=ax, fraction=0.046, pad=0.03); cb.ax.tick_params(labelsize=6); cb.outline.set_linewidth(0.4)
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
    print("balanced:", int(T.balanced.sum()), "of", len(T), "| front:", int(T.front.sum()), "| selected:",
          None if best is None else (best.w_img, best.w_txt, round(best.score, 3)))
    if best is not None:
        for ch, d, w in (("image", im, best.w_img), ("question", tx, best.w_txt)):
            g = d[d.weight == w]
            print(f"{ch}-only at w={w:g}: n={len(g)} median eff {g.eff.median():.3f}, drop {g['drop'].median():.3f}, "
                  f"realism {g.real.median():.3f}; flipped {int(g.crossed.sum())}/{len(g)}")
        print(f"BF01 of the selected pair on drop: {best.bf01_drop:.2f}")


if __name__ == "__main__":
    main(Path(sys.argv[1]) if len(sys.argv) > 1 else CACHE.parent)
