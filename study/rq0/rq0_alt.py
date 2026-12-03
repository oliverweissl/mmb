"""Alternative rules for selecting the RQ0 weight pair, for the user's decision (2026-12-02); see RQ0.ipynb for the
adopted rule. Usage: python study/rq0/rq0_alt.py <RQ0 root> <image root> <paper dir> [tag]; with a tag (e.g. Cell for
another image block) the macros are RQZero<tag>..., the files rq0_<tag>.tex, rq0_rules_<tag>.pdf, rq0_fit_<tag>.pdf, rq0_rrf_<tag>.tex.

All rules use the same pairs of tested weights as rq0_aux.combinations (image-only and text-only runs paired on the same
inputs). Per pair: effectiveness = mean of both channels' median closest approach (capped at the flip, 1); realism = each
channel's median realism (image bigG cosine, question chrF++); imbalance = |difference of the medians of the closest
approach|; a pair is realistic if both channels reach their thresholds (rq0.REAL_MIN).
  1. Pareto: front of the realistic pairs over (effectiveness max, imbalance min).
  2. RRF: reciprocal rank fusion (k=60) of the criteria, over all pairs and over the realistic pairs.
  3. Ideal point: on the Pareto front over min-max normalised effectiveness and realism (each channel on its own
     scale, averaged), optionally balance = 1 - normalised imbalance, the pair with the smallest distance to (1, ..., 1).
  4. Fitted curves: median regression of each channel's effectiveness and realism on the weight (linear, log or
     quadratic, chosen by leave-one-weight-out error); the realistic image weight limit, the image effectiveness there,
     and the text weight with the same fitted effectiveness.
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import statsmodels.formula.api as smf

import rq0
import rq0_aux as aux

COL = aux.COL
K_RRF = 60
M = lambda s: "$" + s + "$"


def table(root: Path, image_root: Path, tag: str = "") -> tuple[pd.DataFrame, pd.DataFrame]:
    runs, steps, _ = aux.load(root, image_root)
    T = aux.combinations(runs, steps, root / "bf01.csv" if not tag else image_root / f"bf01_{root.name}.csv")
    T["pair"] = [f"({a:g}, {b:g})" for a, b in zip(T.w_img, T.w_txt)]
    T["eff"] = T[["image_closest_med", "text_closest_med"]].clip(upper=1).mean(axis=1)
    T["imb"] = (T.image_closest_med - T.text_closest_med).abs()
    T["ok"] = (T.image_real_med >= rq0.REAL_MIN["image"]) & (T.text_real_med >= rq0.REAL_MIN["text"])
    nrm = lambda s: (s - s.min()) / (s.max() - s.min())
    T["E"], T["R"], T["B"] = nrm(T.eff), (nrm(T.image_real_med) + nrm(T.text_real_med)) / 2, 1 - nrm(T.imb)
    return runs, T


def front(D: pd.DataFrame, cols: list[str]) -> np.ndarray:
    """Pareto front, all columns maximised."""
    X = D[cols].to_numpy()
    return np.array([not any((X[j] >= X[i]).all() and (X[j] > X[i]).any() for j in range(len(X))) for i in range(len(X))])


def rrf(D: pd.DataFrame, crit: list[tuple[str, bool]], k: int = K_RRF) -> pd.Series:
    return sum(1 / (k + D[c].rank(ascending=asc, method="min")) for c, asc in crit)


RRF_SETS = {"three": [("eff", False), ("R", False), ("imb", True)],
            "five": [("image_closest_med", False), ("text_closest_med", False), ("image_real_med", False),
                     ("text_real_med", False), ("imb", True)]}
FORMS = {"linear": "{y} ~ weight", "log": "{y} ~ lw", "quadratic": "{y} ~ weight + I(weight**2)"}


def fit(runs: pd.DataFrame) -> dict:
    R = runs.drop_duplicates(["channel", "task", "sut", "input", "weight"]).copy()
    R["eff"], R["lw"] = R.closest.clip(upper=1.0), np.log(R.weight)
    out = {"runs": R}
    for ch in ("image", "text"):
        D = R[R.channel == ch]
        for y in ("eff", "real"):
            best = None
            for name, form in FORMS.items():
                f = form.format(y=y)
                err = np.mean([abs(smf.quantreg(f, D[D.weight != w]).fit(q=0.5).predict(
                    pd.DataFrame({"weight": [w], "lw": [np.log(w)]}))[0] - D[D.weight == w][y].median())
                    for w in D.weight.unique()])
                if best is None or err < best[1]:
                    best = (name, err, smf.quantreg(f, D).fit(q=0.5))
            out[(ch, y)] = best
    return out


def predict(F: dict, ch: str, y: str, w) -> np.ndarray:
    w = np.atleast_1d(np.asarray(w, float))
    return F[(ch, y)][2].predict(pd.DataFrame({"weight": w, "lw": np.log(w)})).to_numpy()


def fit_point(F: dict) -> dict:
    grid = np.round(np.arange(0.25, 5.0001, 0.01), 2)
    ri, rt = predict(F, "image", "real", grid), predict(F, "text", "real", grid)
    wi = grid[ri >= rq0.REAL_MIN["image"]].max()
    ei = predict(F, "image", "eff", wi)[0]
    et = predict(F, "text", "eff", grid)
    wt = grid[np.argmin(abs(et - ei))]
    return dict(wi=wi, ei=ei, wt=wt, rt=predict(F, "text", "real", wt)[0], wt_max=grid[rt >= rq0.REAL_MIN["text"]].max(),
                tested_min_txt=F["runs"][F["runs"].channel == "text"].weight.min())


def fig_rules(T: pd.DataFrame, k2: pd.Series):
    fig, (a, b) = plt.subplots(1, 2, figsize=(7.2, 3.0))
    for ax, x, y in ((a, "imb", "eff"), (b, "E", "R")):
        ax.scatter(T[x][~T.ok], T[y][~T.ok], s=10, c="0.75", label="a channel unrealistic")
        ax.scatter(T[x][T.ok], T[y][T.ok], s=12, c=COL["image"], label="both realistic")
    O = T[T.ok].copy()
    O["nimb"] = -O.imb
    f = O[front(O, ["eff", "nimb"])].sort_values("imb")
    a.plot(f.imb, f.eff, "-", c="k", lw=.8, label="Pareto front (realistic)")
    for _, r in f.iterrows():
        a.annotate(r.pair, (r.imb, r.eff), fontsize=5.5, xytext=(2, 2), textcoords="offset points")
    a.set_xlabel("imbalance (lower is better)"); a.set_ylabel("effectiveness")
    a.legend(fontsize=5.5, loc="lower right")
    F2 = T[front(T, ["E", "R"])].sort_values("E")
    b.plot(F2.E, F2.R, "-", c="k", lw=.8, label="Pareto front")
    b.scatter([1], [1], marker="*", s=80, c=COL["text"], label="ideal point")
    b.plot([k2.E, 1], [k2.R, 1], ":", c=COL["text"], lw=.8)
    b.scatter([k2.E], [k2.R], s=70, facecolors="none", edgecolors=COL["text"], lw=1.2, label="closest: " + k2.pair)
    b.set_xlabel("effectiveness (normalised)"); b.set_ylabel("realism (normalised)")
    b.legend(fontsize=5.5, loc="lower left")
    fig.tight_layout()
    return fig


def fig_fit(F: dict, p: dict):
    R = F["runs"]
    grid = np.linspace(0.25, 5, 200)
    fig, ax = plt.subplots(1, 3, figsize=(7.2, 2.5))
    for ch in ("image", "text"):
        g = R[R.channel == ch].groupby("weight")[["eff", "real"]].median()
        c = COL[ch]
        lo = g.index.min() if ch == "image" else min(g.index.min(), p["wt"])
        gg = grid[grid >= lo - 1e-9]
        ax[0].plot(g.index, g.eff, "o", ms=3, c=c)
        ax[0].plot(gg, predict(F, ch, "eff", gg), "-", c=c, lw=1, label=f"{ch} ({F[(ch, 'eff')][0]})")
        ax[1].plot(g.index, g.real, "o", ms=3, c=c)
        ax[1].plot(gg, predict(F, ch, "real", gg), "-", c=c, lw=1, label=f"{ch} ({F[(ch, 'real')][0]})")
        ax[1].axhline(rq0.REAL_MIN[ch], ls="--", c=c, lw=.6)
        ax[2].plot(g.eff, g.real, "o", ms=3, c=c, label=f"{ch}: steps")
        ax[2].plot(predict(F, ch, "eff", gg), predict(F, ch, "real", gg), "-", c=c, lw=1, label=f"{ch}: fit")
    ax[0].axhline(p["ei"], c="0.5", ls=":", lw=.7)
    for w in (p["wi"], p["wt"]):
        ax[0].axvline(w, c="0.5", ls=":", lw=.7)
    ax[2].scatter([p["ei"]] * 2, [predict(F, "image", "real", p["wi"])[0], p["rt"]], marker="x", c="k", s=20, zorder=5,
                  label="predicted pair")
    ax[0].set_title("effectiveness", fontsize=8); ax[1].set_title("realism", fontsize=8)
    ax[2].set_title("realism vs effectiveness", fontsize=8)
    ax[0].set_xlabel("weight $w$"); ax[1].set_xlabel("weight $w$"); ax[2].set_xlabel("effectiveness")
    for a in ax:
        a.legend(fontsize=5)
    fig.tight_layout()
    return fig


def image_steps(image_root: Path, tag: str) -> dict:
    """Binary-search trajectory of an image-only rerun: tested weights in order and per step realism / crossings."""
    S = pd.read_csv(image_root / "steps.csv").sort_values("step")
    m = {f"RQZero{tag}Traj": r"\ensuremath{" + r" \rightarrow ".join(f"{w:g}" for w in S.w_img) + "}",
         f"RQZero{tag}NSteps": str(len(S))}
    ok = S[S.image_real_med >= rq0.REAL_MIN["image"]]
    if len(ok):
        b = ok.sort_values("w_img").iloc[-1]
        m.update({f"RQZero{tag}WMax": f"{b.w_img:g}", f"RQZero{tag}WMaxReal": f"{b.image_real_med:.2f}",
                  f"RQZero{tag}WMaxEff": f"{b.image_closest_med:.2f}", f"RQZero{tag}WMaxCR": f"{100 * b.image_cr:.0f}"})
    return m


def main_rule(runs: pd.DataFrame, T: pd.DataFrame, paper: Path, tag: str) -> dict:
    """The rule of rq0_aux.select (balanced pairs, Pareto front, trade-off score) and (5) the same rule with VLTest's
    image filter only (median bigG cosine >= 0.90; no question threshold). With a tag, also the RQ0 figure of that block."""
    sel = aux.select(T)
    V = T[T.front & (T.image_real_med >= rq0.REAL_MIN["image"])]
    if not len(V):  # front without the filtered pairs: recompute the front among the filtered balanced pairs
        B = T[T.balanced & (T.image_real_med >= rq0.REAL_MIN["image"])].copy()
        B["e1"], B["e2"] = B.image_closest_med.clip(upper=1), B.text_closest_med.clip(upper=1)
        V = B[front(B, ["e1", "e2", "image_real_med", "text_real_med"])] if len(B) else B
    if tag:
        fig = aux.figure_rq0(runs, T, sel)
        fig.savefig(paper / "figures" / f"rq0_{tag.lower()}.pdf", bbox_inches="tight")
    f = lambda x, d=2: f"{x:.{d}f}"
    m = {"RQZeroAltBalanced": str(int(T.balanced.sum())), "RQZeroAltCombs": str(len(T)),
         "RQZeroAltFront": ", ".join(M(f"({a:g}, {b:g})") for a, b in T[T.front].sort_values("score", ascending=False)[["w_img", "w_txt"]].itertuples(index=False))}
    for name, r in (("Sel", sel), ("ImgOk", V.sort_values("score").iloc[-1] if len(V) else None)):
        if r is None:
            m[f"RQZeroAlt{name}Pair"] = "none"
            continue
        m.update({f"RQZeroAlt{name}Pair": M(f"({r.w_img:g}, {r.w_txt:g})"), f"RQZeroAlt{name}BF": f(r.bf01, 1),
                  f"RQZeroAlt{name}Eff": f(r.eff_mean), f"RQZeroAlt{name}ImgReal": f(r.image_real_med),
                  f"RQZeroAlt{name}TxtReal": f(r.text_real_med), f"RQZeroAlt{name}ClosestImg": f(r.image_closest_med),
                  f"RQZeroAlt{name}ClosestTxt": f(r.text_closest_med), f"RQZeroAlt{name}CRImg": f(100 * r.image_cr, 0),
                  f"RQZeroAlt{name}CRTxt": f(100 * r.text_cr, 0)})
    return m


def main(root: Path, image_root: Path, paper: Path, tag: str = "") -> None:
    runs, T = table(root, image_root, tag)
    m = main_rule(runs, T, paper, tag)
    sfx = f"_{tag.lower()}" if tag else ""
    f = lambda x, d=2: f"{x:.{d}f}"
    # 1. Pareto (effectiveness, balance) over the realistic pairs
    O = T[T.ok].copy()
    O["nimb"] = -O.imb
    P = O[front(O, ["eff", "nimb"])].sort_values("imb")
    m["RQZeroAltParetoFront"] = ", ".join(M(p) for p in P.pair)
    eq = P.assign(g=(P.image_cr - P.text_cr).abs()).sort_values(["g", "imb"]).iloc[0]
    m.update(RQZeroAltEqPair=M(eq.pair), RQZeroAltEqCR=f(100 * eq.image_cr, 0), RQZeroAltEqEff=f(eq.eff), RQZeroAltEqImb=f(eq.imb))
    # 2. RRF
    rows = []
    for scope, D in (("all", T), ("realistic", T[T.ok])):
        for name, crit in RRF_SETS.items():
            tops = {k: list(D.assign(s=rrf(D, crit, k)).sort_values("s", ascending=False).pair.head(3)) for k in (1, 10, 60)}
            top = D.assign(s=rrf(D, crit)).sort_values("s", ascending=False).iloc[0]
            rows.append((scope, "3" if name == "three" else "5", ", ".join(M(p) for p in tops[60]),
                         "yes" if top.ok else "no", "stable" if tops[1][0] == tops[10][0] == tops[60][0] else "changes"))
    tab = ["\\begin{tabular}{llllr}", "\\toprule",
           "Pairs & Criteria & Top 3 ($k=60$) & Top realistic & Top for $k\\in\\{1,10,60\\}$\\\\", "\\midrule"]
    tab += [" & ".join(r) + "\\\\" for r in rows] + ["\\bottomrule", "\\end{tabular}"]
    (paper / "generated" / "tables").mkdir(parents=True, exist_ok=True)
    (paper / "generated" / "tables" / f"rq0_rrf{sfx}.tex").write_text("% Generated by mmb study/rq0/rq0_alt.py; do not edit.\n" + "\n".join(tab) + "\n")
    # 3. ideal point
    k2 = None
    for name, cols in (("Two", ["E", "R"]), ("Three", ["E", "R", "B"])):
        D = T[front(T, cols)].copy()
        D["d"] = np.sqrt(((1 - D[cols]) ** 2).sum(axis=1))
        r = D.sort_values("d").iloc[0]
        m.update({f"RQZeroAltIdeal{name}Pair": M(r.pair), f"RQZeroAltIdeal{name}Dist": f(r.d),
                  f"RQZeroAltIdeal{name}Eff": f(r.eff), f"RQZeroAltIdeal{name}Imb": f(r.imb),
                  f"RQZeroAltIdeal{name}CRImg": f(100 * r.image_cr, 0), f"RQZeroAltIdeal{name}CRTxt": f(100 * r.text_cr, 0),
                  f"RQZeroAltIdeal{name}Real": "yes" if r.ok else "no"})
        if name == "Two":
            k2 = r
    # 4. fitted curves
    F = fit(runs)
    p = fit_point(F)
    for ch, C in (("image", "Img"), ("text", "Txt")):
        for y, Y in (("eff", "Eff"), ("real", "Real")):
            m[f"RQZeroAltFit{C}{Y}Form"] = F[(ch, y)][0]
            m[f"RQZeroAltFit{C}{Y}Err"] = f(F[(ch, y)][1], 3)
    m.update(RQZeroAltFitWImg=f"{p['wi']:g}", RQZeroAltFitEffImg=f(p["ei"]), RQZeroAltFitWTxt=f"{p['wt']:g}",
             RQZeroAltFitRealTxt=f(p["rt"]), RQZeroAltFitWTxtMax=f"{p['wt_max']:g}", RQZeroAltFitMinTxt=f"{p['tested_min_txt']:g}")
    if tag:
        m = {k.replace("RQZeroAlt", f"RQZero{tag}"): v for k, v in m.items()}
        m.update(image_steps(image_root, tag))
    (paper / "generated" / f"rq0_alt{sfx}.tex").write_text("% Generated by mmb study/rq0/rq0_alt.py; do not edit.\n" +
        "".join(f"\\newcommand{{\\{k}}}{{{v}}}\n" for k, v in m.items()))
    fig_rules(T, k2).savefig(paper / "figures" / f"rq0_rules{sfx}.pdf", bbox_inches="tight")
    fig_fit(F, p).savefig(paper / "figures" / f"rq0_fit{sfx}.pdf", bbox_inches="tight")
    for k, v in m.items():
        print(k, v)


if __name__ == "__main__":
    main(Path(sys.argv[1]), Path(sys.argv[2]), Path(sys.argv[3]), sys.argv[4] if len(sys.argv) > 4 else "")
