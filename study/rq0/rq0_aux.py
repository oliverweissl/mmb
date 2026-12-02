"""Loading, plotting and export helpers for RQ0.ipynb (the rule itself lives in rq0.py)."""
import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

import rq0

# figure text is set by LaTeX (as in the paper); TinyTeX if latex is not on PATH
import os, shutil
_tt = Path.home() / ".TinyTeX/bin/x86_64-linux"
if not shutil.which("latex") and _tt.exists():
    os.environ["PATH"] = f"{_tt}{os.pathsep}{os.environ['PATH']}"
plt.rcParams.update({"text.usetex": True, "font.family": "serif"})

COL = {"image": "#2a6f97", "text": "#c8553d"}
OFF = {"image": -0.035, "text": 0.035}  # channels side by side at a shared weight
WIDTH = 0.06  # < the smallest bisection gap (0.125) so boxes of nearby weights do not overlap


def _read(root: Path, channel: str | None = None) -> pd.DataFrame:
    files = sorted(root.glob("step*/runs.csv"), key=lambda f: int(f.parent.name[4:]))
    runs = pd.concat([pd.read_csv(f) for f in files], ignore_index=True)
    if "real" not in runs:  # summarised before the chrF++ text realism (2026-12-01): bigG cosine on both channels
        runs["real"] = runs["cos"]
    return runs if channel is None else runs[runs.channel == channel]


def load(root: Path, image_root: Path | None = None) -> tuple[pd.DataFrame, pd.DataFrame, dict]:
    """All summarised steps (runs.csv), one row per step, and the final decision ({} while the search runs).
    image_root: text-only rerun (RQ0_TEXT_ONLY) in root; the image-only runs come from the first calibration in
    image_root. Steps are then the text steps of root, and the weights are only selected over pairs."""
    if image_root is not None:
        runs = pd.concat([_read(image_root, "image"), _read(root, "text")], ignore_index=True)
        steps = pd.DataFrame([rq0.step_row(g[g.channel == "text"]) for _, g in runs[runs.channel == "text"].groupby("step")])
        return runs, steps, {}
    runs = _read(root)
    n = runs.groupby(["step", "channel"]).size().unstack()
    assert n.nunique().max() == 1, f"unequal run counts per step: {n}"  # never decide on partial steps
    steps = pd.DataFrame([rq0.step_row(g) for _, g in runs.groupby("step")])
    d = root / "decision.json"
    decision = json.loads(d.read_text()) if d.exists() else {}
    return runs, steps, decision if decision.get("done") else {}


def adopted(steps: pd.DataFrame, decision: dict) -> tuple[pd.Series, str, bool]:
    """Adopted step, stop reason and whether it is preliminary (search still running: Pareto pick so far)."""
    if decision:
        reason = "realistic and balanced" if decision["reason"] == "realistic and balanced" else "Pareto-best step"
        return steps.set_index("step").loc[decision["adopted_step"]], reason, False
    return steps.set_index("step").loc[int(rq0._pareto(steps)["step"])], "Pareto-best step so far", True


def per_cell(runs: pd.DataFrame) -> pd.DataFrame:
    """Crossing rate, median closest approach and median cosine per step, channel, task and model."""
    return runs.groupby(["step", "channel", "task", "sut"]).agg(
        w=("weight", "first"), cr=("crossed", "mean"), closest=("closest", "median"), cos=("cos", "median"), real=("real", "median"),
        n=("crossed", "size")).round(3)


def figure(runs: pd.DataFrame, title: str | None = None):
    """Closest approach and cosine per tested weight; image and text overlaid, step numbers above the boxes."""
    fig, axes = plt.subplots(1, 2, figsize=(7.2, 2.7), sharex=True)
    panels = [("closest", "effectiveness", 1.0), ("real", "realism", None)]
    for ax, (val, lab, ref) in zip(axes, panels):
        for ch in COL:
            g = runs[runs.channel == ch]
            for (w, k), gg in g.groupby(["weight", "step"]):
                x = w + OFF[ch]
                ax.boxplot(gg[val], positions=[x], widths=WIDTH, patch_artist=True, showfliers=False,
                           manage_ticks=False, boxprops=dict(facecolor=COL[ch], alpha=0.35, edgecolor=COL[ch], lw=0.7),
                           medianprops=dict(color=COL[ch], lw=1.2), whiskerprops=dict(color=COL[ch], lw=0.7),
                           capprops=dict(color=COL[ch], lw=0.7))
                jit = np.random.default_rng(k).uniform(-0.015, 0.015, len(gg))
                ax.scatter(x + jit, gg[val], s=4, color=COL[ch], alpha=0.6, lw=0, zorder=3)
            med = g.groupby("weight")[val].median()
            ax.plot(med.index + OFF[ch], med.values, color=COL[ch], lw=0.8, alpha=0.8)
        # one step label per tested weight: grey when both channels tested it in that step, else the channel colour
        tested = runs.groupby(["step", "weight"]).channel.unique()
        for (k, w), chs in tested.items():
            both = len(chs) == 2
            ax.annotate(str(k), (w + (0 if both else OFF[chs[0]]), 1.0), xycoords=("data", "axes fraction"),
                        ha="center", va="bottom", fontsize=6, color="0.25" if both else COL[chs[0]])
        if ref is not None:
            ax.axhline(ref, color="0.3", lw=0.8, ls="--")
        ax.set_xlabel("$w$")
        ax.set_ylabel(lab)
        ax.set_xlim(min(0.7, runs.weight.min() - 0.3), 5.3)
        ax.set_xticks(range(1, 6))
        ax.spines[["top", "right"]].set_visible(False)
    # symlog: linear below 1 (no flip), log above; linscale 0.6 puts the flip line near the middle
    axes[0].set_yscale("symlog", linthresh=1, linscale=0.6)
    axes[0].set_yticks([0, 0.5, 1, 2, 4], ["0", "0.5", "1", "2", "4"])
    axes[0].set_ylim(0, 4.5)
    for ch in COL:
        axes[0].plot([], [], color=COL[ch], lw=6, alpha=0.5, label=f"{ch} only")
    axes[0].legend(frameon=False, fontsize=7, loc="upper left")
    if title:
        fig.suptitle(title, fontsize=8, y=1.04)
    fig.tight_layout()
    return fig


def figure_pareto(runs: pd.DataFrame, title: str | None = None, axes=None, sel: dict | None = None):
    """Realism against effectiveness, one panel per channel: per tested weight the densest half of the runs (Gaussian KDE,
    nested highest-density regions shaded darker towards the core, no outline), coloured light (small w) to dark (large
    w), and the median as a marker with a "Iter k: $w=...$" label pointing at it joined to it. No lines between steps, so the Pareto front can be read off."""
    from matplotlib.colors import LinearSegmentedColormap
    from scipy.stats import gaussian_kde
    own = axes is None
    if own:
        fig, axes = plt.subplots(1, 2, figsize=(7.2, 3.2), sharex=True)
    fig = axes[0].figure
    for ax, ch in zip(axes, COL):
        ax.set_box_aspect(1)
        ax.set_xscale("symlog", linthresh=1, linscale=0.6)  # set first: the KDE is computed in the plotted (scaled) x
        fwd = ax.xaxis.get_transform()
        inv = fwd.inverted()
        g = runs[runs.channel == ch]
        base = np.array(plt.matplotlib.colors.to_rgb(COL[ch]))
        ramp = LinearSegmentedColormap.from_list(ch, [0.45 * base + 0.55, base, 0.55 * base])  # tint -> hue -> shade
        ws = sorted(g.weight.unique())
        meds = []
        for i, w in enumerate(ws):
            c = ramp(i / max(len(ws) - 1, 1))
            gg = g[g.weight == w].drop_duplicates(["task", "sut", "input"])  # a weight reused by two steps: same runs
            xs = fwd.transform(gg.closest.clip(lower=0).to_numpy()[:, None])[:, 0]
            pts = np.vstack([xs, gg.real.to_numpy()])
            kde = gaussian_kde(pts)
            dens = kde(pts)
            X, Y = np.meshgrid(np.linspace(xs.min() - 0.3, xs.max() + 0.3, 150),
                               np.linspace(gg.real.min() - 0.05, gg.real.max() + 0.05, 150))
            Z = kde(np.vstack([X.ravel(), Y.ravel()])).reshape(X.shape)
            Xd = inv.transform(X.ravel()[:, None])[:, 0].reshape(X.shape)
            for q in (0.5, 0.7, 0.85):  # densest 50%, 30%, 15% of the runs: denser = darker
                ax.contourf(Xd, Y, Z, levels=[np.quantile(dens, q), Z.max() + 1], colors=[c], alpha=0.14, zorder=1)
            mx, my = gg.closest.median(), gg.real.median()
            ax.scatter([mx], [my], s=20, color=c, edgecolor="white", lw=0.6, zorder=5)
            ks = ",".join(str(k) for k in sorted(g[g.weight == w].step.unique()))
            lab = f"$w={w:g}$"
            if sel and sel.get(ch) == w:
                lab = r"{\boldmath$w=" + f"{w:g}" + "$}"  # the adopted weight of this channel
            meds.append((mx, my, lab, "black"))
        ax.axvline(1.0, color="0.3", lw=0.8, ls="--")
        ax.set_xticks([0, 0.5, 1, 2], ["0", "0.5", "1", "2"])
        ax.set_xlim(0, 2.05)
        ax.set_ylim(top=1.02)
        ax.set_xlabel("effectiveness")
        ax.set_title(f"{ch} only", fontsize=9, color=COL[ch])
        ax.spines[["top", "right"]].set_visible(False)
        ax._meds = meds
    for ax, lab in zip(axes, ("realism (bigG cosine)", "realism (chrF++)")):  # own scale per channel, no threshold
        ax.set_ylabel(lab)
    if title:
        fig.suptitle(title, fontsize=8)
    if own:
        fig.tight_layout()
        for ax in axes:
            _place_labels(fig, ax, ax._meds)
    return fig


def _place_labels(fig, ax, meds) -> None:
    """Label each median near it with a thin arrow: per label the candidate offset (nearest first) that stays inside
    the axes and overlaps the fewest labels and median markers placed so far. Bold labels (adopted weights) go first."""
    from matplotlib.text import Text
    r = fig.canvas.get_renderer()
    order = sorted(range(len(meds)), key=lambda k: "textbf" not in meds[k][2])
    pts = [ax.transData.transform((x, y)) for x, y, *_ in meds]
    taken = [(px - 5, py - 5, px + 5, py + 5) for px, py in pts]
    angs = np.deg2rad([20, 160, -20, -160, 45, 135, -45, -135, 0, 180, 70, 110, -70, -110])
    cands = [(d * np.cos(a), d * np.sin(a)) for d in (6, 10, 15, 21, 28, 36, 45, 55, 66) for a in angs]
    hit = lambda a, b: not (a[2] < b[0] or b[2] < a[0] or a[3] < b[1] or b[3] < a[1])
    ab = ax.get_window_extent(r)
    inside = lambda b: b[0] >= ab.x0 + 1 and b[2] <= ab.x1 - 1 and b[1] >= ab.y0 + 1 and b[3] <= ab.y1 - 1
    for k in order:
        x, y, s, c = meds[k]
        best = None
        for n, (dx, dy) in enumerate(cands):
            t = ax.annotate(s, (x, y), xytext=(dx, dy), textcoords="offset points", fontsize=6.5, color=c,
                            ha="left" if dx > 0.5 else ("right" if dx < -0.5 else "center"),
                            va="bottom" if dy > 0.5 else ("top" if dy < -0.5 else "center"),
                            zorder=6, arrowprops=dict(arrowstyle="-|>", mutation_scale=6, color="0.3", lw=0.5, shrinkA=0, shrinkB=3))
            t.update_positions(r)
            bb = Text.get_window_extent(t, r)  # the text alone: Annotation's extent includes the leader line
            box = (bb.x0, bb.y0, bb.x1, bb.y1)
            cost = (0 if inside(box) else 1000) + 10 * sum(hit(box, o) for o in taken) + n / 1000
            if best is None or cost < best[0]:
                if best is not None:
                    best[1].remove()
                best = (cost, t, box)
            else:
                t.remove()
            if cost < 1:
                break
        taken.append(best[2])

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


# --- post-hoc selection over all pairs of tested weights ----------------------------------------------------------
# The image-only runs depend only on w_img and the text-only runs only on w_txt (same matched inputs), so every tested
# image weight can be paired with every tested text weight and tested with the step rule (rq0.step_row).


def combinations(runs: pd.DataFrame, steps: pd.DataFrame, cache: Path | None = None) -> pd.DataFrame:
    """step_row for every (tested w_img, tested w_txt), plus the Bayesian Wilcoxon BF01 of the paired closest approaches
    (cached in `cache`, ~10 s per pair); balanced = BF01 > BF_MIN (evidence for equal effectiveness), which replaces
    the frequentist p > ALPHA (absence of evidence) of the search steps."""
    df = runs.drop_duplicates(["channel", "task", "sut", "input", "weight"])  # a weight reused by two steps: same runs
    im, tx = df[df.channel == "image"], df[df.channel == "text"]
    rows = []
    for wi in sorted(im.weight.unique()):
        for wt in sorted(tx.weight.unique()):
            r = rq0.step_row(pd.concat([im[im.weight == wi], tx[tx.weight == wt]]).assign(step=0))
            k = steps[(steps.w_img == wi) & (steps.w_txt == wt)].step if "w_img" in steps else []
            r["step"] = int(k.iloc[0]) if len(k) else None
            rows.append(r)
    T = pd.DataFrame(rows)
    C = pd.read_csv(cache) if cache is not None and cache.exists() else pd.DataFrame(columns=["w_img", "w_txt", "bf01", "delta", "rhat"])
    new = []
    for _, r in T.iterrows():
        if ((C.w_img == r.w_img) & (C.w_txt == r.w_txt)).any():
            continue
        a = im[im.weight == r.w_img].set_index(["task", "sut", "input"]).closest
        b = tx[tx.weight == r.w_txt].set_index(["task", "sut", "input"]).closest
        j = a.index.intersection(b.index)
        bf, dl, rh = bf01_signrank(a[j].to_numpy(), b[j].to_numpy())
        new.append(dict(w_img=r.w_img, w_txt=r.w_txt, bf01=bf, delta=dl, rhat=rh))
    if new:
        C = pd.concat([C, pd.DataFrame(new)], ignore_index=True)
        if cache is not None:
            C.to_csv(cache, index=False)
    T = T.merge(C, on=["w_img", "w_txt"])
    # search order of each channel's weights (first step that tested it), for the matrix panel
    first = df.groupby(["channel", "weight"]).step.min()
    T.attrs["order"] = {ch: list(first[ch].sort_values().index) for ch in ("image", "text")}
    T["balanced_freq"] = T.balanced
    T["balanced"] = T.bf01 > BF_MIN
    T["eff"] = T[["image_closest_med", "text_closest_med"]].min(axis=1)
    # realism on each channel's own scale (bigG cosine, chrF++): margins above the channel's threshold
    mg = pd.concat([T[f"{c}_real_med"] - rq0.REAL_MIN[c] for c in ("image", "text")], axis=1)
    T["real"], T["real_mean"] = mg.min(axis=1), mg.mean(axis=1)
    T["eff_mean"] = T[["image_closest_med", "text_closest_med"]].mean(axis=1)
    # trade-off score: geometric mean of the min-max normalised (over all pairs) mean effectiveness (capped at the flip,
    # 1) and mean realism; zero when either is at its worst, so it rewards pairs that give up neither
    nrm = lambda s: (s - s.min()) / (s.max() - s.min())
    T["score"] = np.sqrt(nrm(T.eff_mean.clip(upper=1)) * nrm(T.real_mean))
    # Pareto front of the balanced pairs on four objectives, all maximised: each channel's median effectiveness (capped
    # at the flip, 1) and median realism (on its own scale); a pair is on the front if no balanced pair is at least as
    # good on all four and better on one
    obj = np.column_stack([T.image_closest_med.clip(upper=1), T.text_closest_med.clip(upper=1),
                           T.image_real_med, T.text_real_med])
    bal = T.balanced.to_numpy()
    T["front"] = [bool(bal[i]) and not any(bal[j] and (obj[j] >= obj[i]).all() and (obj[j] > obj[i]).any()
                                            for j in range(len(T))) for i in range(len(T))]
    return T



def select(T: pd.DataFrame) -> pd.Series:
    """The adopted pair: among the balanced pairs (BF01 > BF_MIN) on the Pareto front of both channels' effectiveness
    and realism, the one with the best trade-off score."""
    return T[T.front].sort_values("score").iloc[-1]


def _matrix_panel(ax, T: pd.DataFrame, sel: pd.Series):
    """All pairs of tested weights. Balanced pairs (BF01 > BF_MIN): shade = trade-off score (greyscale, darker =
    better), number = BF01. Unbalanced pairs: white and hatched, no number. Heavy outline: the adopted pair."""
    from matplotlib.colors import LinearSegmentedColormap
    from matplotlib.patches import Rectangle
    # rows and columns in the order the binary search tested the weights (step 1 first)
    wi, wt = T.attrs["order"]["image"], T.attrs["order"]["text"]
    piv = lambda v: T.pivot(index="w_img", columns="w_txt", values=v).loc[wi, wt].to_numpy()
    S, BF, Bal, Fr = piv("score"), piv("bf01"), piv("balanced").astype(bool), piv("front").astype(bool)
    vmax = np.ceil(S[Bal].max() * 10) / 10
    grey = LinearSegmentedColormap.from_list("grey", plt.get_cmap("Greys")(np.linspace(0.05, 0.62, 256)))  # outlines stay visible
    im = ax.imshow(np.where(Bal, S, np.nan), cmap=grey, vmin=0, vmax=vmax, origin="lower", aspect="auto")
    for i in range(len(wi)):
        for j in range(len(wt)):
            if not Bal[i, j]:
                ax.add_patch(Rectangle((j - .5, i - .5), 1, 1, fc="white", hatch="////", ec="0.7", lw=0))
                continue
            ax.text(j, i, f"{BF[i, j]:.1f}", ha="center", va="center", fontsize=6, color="0.1")
            if Fr[i, j]:  # on the Pareto front: thin outline
                ax.add_patch(Rectangle((j - .45, i - .45), .9, .9, fill=False, ec="black", lw=0.6, ls=":", zorder=3))
    i, j = wi.index(sel.w_img), wt.index(sel.w_txt)
    ax.add_patch(Rectangle((j - .5, i - .5), 1, 1, fill=False, ec="black", lw=2.0, zorder=4))
    ax.set_xticks(range(len(wt)), [f"{w:g}" for w in wt], fontsize=6.5, rotation=45)
    ax.set_yticks(range(len(wi)), [f"{w:g}" for w in wi], fontsize=6.5)
    ax.set_xlim(-.5, len(wt) - .5)
    ax.set_ylim(-.5, len(wi) - .5)
    ax.set_box_aspect(1)
    ax.set_xlabel(r"$w_\mathrm{txt}$ (search order $\rightarrow$)")
    ax.set_ylabel(r"$w_\mathrm{img}$ (search order $\rightarrow$)")
    ax.yaxis.set_label_coords(-0.3, 0.5)
    ax.set_title("weight pairs", fontsize=9)
    ax.tick_params(length=0)
    for sp in ax.spines.values():
        sp.set_visible(False)
    return im


def figure_rq0(runs: pd.DataFrame, T: pd.DataFrame, sel: pd.Series, title: str | None = None):
    """The paper figure: realism against effectiveness of the image-only and the text-only runs (KDE panels, adopted
    weights in bold) and the matrix of all weight pairs; every panel's plot area is square (colour bar outside)."""
    fig = plt.figure(figsize=(7.4, 2.75))
    gs = fig.add_gridspec(1, 3, width_ratios=[1, 1, 1.12], wspace=0.42)
    a0 = fig.add_subplot(gs[0])
    a1 = fig.add_subplot(gs[1], sharex=a0)
    a2 = fig.add_subplot(gs[2])
    figure_pareto(runs, axes=[a0, a1], sel={"image": sel.w_img, "text": sel.w_txt})
    im = _matrix_panel(a2, T, sel)
    cb = fig.colorbar(im, ax=a2, fraction=0.046, pad=0.04)
    cb.set_label("trade-off score", fontsize=7)
    cb.ax.tick_params(labelsize=6)
    cb.outline.set_visible(False)
    if title:
        fig.suptitle(title, fontsize=8)
    fig.canvas.draw()
    for ax in (a0, a1):
        _place_labels(fig, ax, ax._meds)
    return fig


def macros(runs: pd.DataFrame, steps: pd.DataFrame, T: pd.DataFrame, sel: pd.Series) -> dict:
    f = lambda x, d=2: "--" if pd.isna(x) else f"{x:.{d}f}"
    pair = lambda wi, wt: T[(T.w_img == wi) & (T.w_txt == wt)].iloc[0]
    med = lambda ch, w, v: runs[(runs.channel == ch) & (runs.weight == w)].drop_duplicates(["task", "sut", "input"])[v].median()
    m = {
        "RQZeroWImg": f"{sel.w_img:g}", "RQZeroWTxt": f"{sel.w_txt:g}", "RQZeroSteps": str(len(steps)),
        "RQZeroAdoptedStep": str(int(sel.step)) if pd.notna(sel.step) else "--", "RQZeroBF": f(sel.bf01, 1),
        "RQZeroPairs": str(int(sel.pairs)),
        "RQZeroCRImg": f(100 * sel.image_cr, 1), "RQZeroCRTxt": f(100 * sel.text_cr, 1),
        "RQZeroCosImg": f(sel.image_cos_med), "RQZeroCosTxt": f(sel.text_cos_med),
        "RQZeroClosestImg": f(sel.image_closest_med), "RQZeroClosestTxt": f(sel.text_closest_med),
        "RQZeroInputs": str(runs.groupby("task").input.nunique().iloc[0]), "RQZeroModels": str(runs.sut.nunique()),
        "RQZeroNImg": str(runs[runs.channel == "image"].weight.nunique()), "RQZeroNTxt": str(runs[runs.channel == "text"].weight.nunique()),
        "RQZeroCombs": str(len(T)), "RQZeroBalanced": str(int(T.balanced.sum())),
        "RQZeroBothReal": str(int((T.balanced & T.realistic).sum())),
        # per unit of weight (same w on both channels)
        "RQZeroTwoImg": f(med("image", 2, "closest")), "RQZeroTwoTxt": f(med("text", 2, "closest")),
        "RQZeroThreeImg": f(med("image", 3, "closest")), "RQZeroThreeTxt": f(med("text", 3, "closest")),
        "RQZeroFiveCosImg": f(med("image", 5, "cos")), "RQZeroFiveCosTxt": f(med("text", 5, "cos")),
        "RQZeroCosTxtOne": f(med("text", 1, "cos")), "RQZeroCosTxtNext": f(med("text", 1.125, "cos")),
        "RQZeroCosImgMax": f(med("image", 2.875, "cos")),
        # selected pair per task (text realism)
        "RQZeroSelCosTxtPope": f(runs[(runs.channel == "text") & (runs.weight == sel.w_txt) & (runs.task == "pope")].drop_duplicates(["sut", "input"]).cos.median()),
        "RQZeroSelCosTxtImagenet": f(runs[(runs.channel == "text") & (runs.weight == sel.w_txt) & (runs.task == "imagenet")].drop_duplicates(["sut", "input"]).cos.median()),
    }
    B = T[T.balanced].sort_values("score", ascending=False)
    alt = {"Sel": sel, "Second": B.iloc[1], "MostReal": B.sort_values("real_mean").iloc[-1],
           "MostEff": B.sort_values("eff_mean").iloc[-1], "Eq": pair(1, 1), "Old": pair(2.75, 1.25)}
    for name, r in alt.items():
        m.update({f"RQZero{name}Pair": f"({r.w_img:g},{r.w_txt:g})", f"RQZero{name}Eff": f(r.eff_mean),
                  f"RQZero{name}Real": f(r.real_mean), f"RQZero{name}Score": f(r.score), f"RQZero{name}BF": f(r.bf01, 1)})
    # search order of each channel (text-only rerun: steps have no image weight, take the order from the runs)
    traj = lambda ws: r"\ensuremath{" + r" \rightarrow ".join(f"{w:g}" for w in ws) + "}"
    m.update({"RQZeroTrajImg": traj(T.attrs["order"]["image"]), "RQZeroTrajTxt": traj(T.attrs["order"]["text"])})
    m.update({"RQZeroBFMin": f"{BF_MIN:g}", "RQZeroBalancedFreq": str(int(T.balanced_freq.sum())),
              "RQZeroWilcoxonPSel": f(sel.p_wilcoxon)})
    return m


def export(fig, mac: dict, paper: Path) -> None:
    """figures/rq0.pdf and generated/rq0.tex in the paper (the figure is saved without the notebook title)."""
    (paper / "figures").mkdir(exist_ok=True)
    fig.suptitle("")
    fig.savefig(paper / "figures" / "rq0.pdf", bbox_inches="tight")
    (paper / "generated" / "rq0.tex").write_text("% Generated by mmb RQ0.ipynb; do not edit.\n" +
        "".join(f"\\newcommand{{\\{k}}}{{{v}}}\n" for k, v in mac.items()))
