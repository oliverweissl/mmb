"""Decision-space figure (DRAFT): a 2-D projection of the SUT's decision space
for one run.  Every scored input of the run is one point: its vector of
candidate log-probabilities (log-softmax over the K candidates), coloured by the
predicted answer (limited to the true answer and its competitor).  Axis 1 is
the decision direction (competitor minus true answer, scaled by 1/sqrt 2), so
the decision boundary between the two answers is exactly the line x = 0;
axis 2 is the first principal component of what remains.  The four inputs of
the stage-2 square (seed, image part alone, question part alone, both) are
marked, joined by the arrows of the square, and point to their examples."""
import json, sys, textwrap
from pathlib import Path
import numpy as np, pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.offsetbox import OffsetImage, AnnotationBbox, VPacker, TextArea
from PIL import Image
from sklearn.decomposition import PCA
from sklearn.svm import SVC

RUN = Path("runs/RQ1/runs/imagenet/internvl/RQ1_imagenet_internvl_seed_106_1796681879")
BLUE, RED = "#1a5fb4", "#b3261e"


def lsm(L):
    L = np.asarray(L, float)
    return L - np.logaddexp.reduce(L, axis=1, keepdims=True)


def main(paper):
    st = json.loads((RUN / "stats.json").read_text())
    s2 = json.loads((RUN / "stage2_isolation.json").read_text())
    cats = st["categories"]; truth = cats.index(st["anchor_argmax"])
    tr = pd.read_parquet(RUN / "trace.parquet"); ct = pd.read_parquet(RUN / "canonical_trace.parquet")
    cl = ct[ct.stage == "stage2_classify"].reset_index(drop=True)          # image alone, question alone, both
    L = lsm(np.stack(list(tr.logprobs) + list(ct.logprobs)))
    comp = int(pd.Series(np.r_[tr.argmax, ct.argmax])[lambda a: a != truth].mode()[0])
    am = L.argmax(1); keep = np.isin(am, [truth, comp])
    four = lsm(np.stack([st["anchor_logprobs"], *cl.logprobs]))
    w = np.zeros(L.shape[1]); w[comp], w[truth] = 1 / np.sqrt(2), -1 / np.sqrt(2)
    R = L[keep] - np.outer(L[keep] @ w, w); pca = PCA(1).fit(R)
    proj = lambda M: np.c_[M @ w, pca.transform(M - np.outer(M @ w, w))[:, 0]]
    Z = proj(L[keep]); F = proj(four); y = (am[keep] == truth).astype(int)
    assert ((Z[:, 0] >= 0) == (y == 0)).all(), "the line x = 0 must separate the answers (ties lie on it)"

    fig, ax = plt.subplots(figsize=(7.0, 5.6))
    pad = 0.15 * (np.r_[Z, F].max(0) - np.r_[Z, F].min(0))
    lo, hi = np.r_[Z, F].min(0) - pad, np.r_[Z, F].max(0) + pad
    ax.axvspan(0, hi[0], color="0.88", lw=0)
    ax.axvline(0, color="0.3", lw=1.2, ls="--")
    ax.scatter(Z[y == 1, 0], Z[y == 1, 1], s=6, c=BLUE, alpha=0.35, lw=0, label=f"answer {cats[truth]}")
    ax.scatter(Z[y == 0, 0], Z[y == 0, 1], s=10, c=RED, alpha=0.8, lw=0, label=f"answer {cats[comp]}")
    names = ["seed", "image", "text", "both"]
    ok = [1] + [int(a == truth) for a in cl.argmax]
    kw = dict(arrowstyle="-|>", lw=1.4, color="0.15", shrinkA=6, shrinkB=6, mutation_scale=12)
    for a, b in [(0, 1), (0, 2), (1, 3), (2, 3)]:
        ax.annotate("", F[b], F[a], arrowprops=kw)
    ax.scatter(F[:, 0], F[:, 1], s=70, c=[BLUE if o else RED for o in ok], edgecolor="k", zorder=5)
    orig = Image.open(RUN / "origin.png").convert("RGB").resize((110, 110))
    on = Image.open(RUN / "stage1_on.png").convert("RGB").resize((110, 110))
    q0, q1 = s2["seed_question"], s2["question_txt"]
    ex = [(orig, q0), (on, q0), (orig, q1), (on, q1)]
    g = [st["anchor_g"], s2["g_img"], s2["g_txt"], s2["g_both"]]
    spots = [(0.12, 0.62), (0.50, 0.14), (0.33, 0.84), (0.70, 0.40)]       # axes-fraction positions of the examples
    for i in range(4):
        parts = [TextArea(names[i], textprops=dict(fontsize=8, weight="bold"))]
        if names[i] != "text":
            parts.append(OffsetImage(np.asarray(ex[i][0]), zoom=0.45))
        if names[i] != "image":
            parts.append(TextArea("\n".join(textwrap.wrap(ex[i][1], 24)), textprops=dict(fontsize=6.5, family="monospace", backgroundcolor="white")))
        box = VPacker(children=parts, align="center", pad=1, sep=2)
        ab = AnnotationBbox(box, F[i], xybox=spots[i], xycoords="data", boxcoords="axes fraction",
                            frameon=False,
                            arrowprops=dict(arrowstyle="<-", color="0.4", lw=0.9, shrinkA=0, shrinkB=6))
        ax.add_artist(ab)
    ax.set_xlim(lo[0], hi[0]); ax.set_ylim(lo[1], hi[1])
    ax.set_xticks([]); ax.set_yticks([])
    ax.text(0.08, 0.86, cats[truth], transform=ax.transAxes, fontsize=11, color=BLUE, ha="center")
    ax.text(0.5 * hi[0], hi[1] - 0.08 * (hi[1] - lo[1]), cats[comp], fontsize=11, color=RED, ha="center")
    for s in ax.spines.values(): s.set_visible(False)
    fig.savefig(Path(paper) / "figures" / "decision_space.pdf", bbox_inches="tight")
    out = Path("runs/RQ1/analysis"); out.mkdir(parents=True, exist_ok=True)
    fig.savefig(out / "decision_space.png", dpi=150, bbox_inches="tight")
    print(dict(n=int(keep.sum()), truth=cats[truth], comp=cats[comp], flips=int((y == 0).sum()),
               F=F.round(2).tolist(), xlim=[float(lo[0]), float(hi[0])]))


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else "../6af72b4ebb77bd75e414baf7")
