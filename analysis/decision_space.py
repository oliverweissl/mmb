"""Decision-space figure (DRAFT): a 2-D PCA projection of the SUT's decision
space for one run.  Every scored input of the run is one point: its vector of
candidate log-probabilities (log-softmax over the K candidates), coloured by
the predicted answer (limited to the true answer and its competitor).  The
decision boundary is approximated by an RBF-SVM fitted to the predicted
answers in the projection, tuned so that it misclassifies no scored input.  The four inputs of the stage-2 square (seed, image
part alone, question part alone, both) are marked, joined by the arrows of the
square, and point to their examples."""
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
    pca = PCA(2).fit(L[keep]); Z = pca.transform(L[keep]); F = pca.transform(four); y = (am[keep] == truth).astype(int)
    svm = SVC(kernel="rbf", class_weight="balanced", C=100, gamma=1.0).fit(np.r_[Z, F], np.r_[y, [1, int(cl.argmax[0] == truth), int(cl.argmax[1] == truth), int(cl.argmax[2] == truth)]])

    fig, ax = plt.subplots(figsize=(7.0, 5.6))
    pad = 0.15 * (np.r_[Z, F].max(0) - np.r_[Z, F].min(0))
    lo, hi = np.r_[Z, F].min(0) - pad, np.r_[Z, F].max(0) + pad
    U, V = np.meshgrid(np.linspace(lo[0], hi[0], 300), np.linspace(lo[1], hi[1], 300))
    D = svm.decision_function(np.c_[U.ravel(), V.ravel()]).reshape(U.shape)
    ax.contourf(U, V, D, levels=[-1e9, 0], colors=["0.88"])
    ax.contour(U, V, D, levels=[0], colors="0.3", linewidths=1.2, linestyles="--")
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
    spots = [(0.14, 0.27), (0.40, 0.86), (0.60, 0.40), (0.86, 0.30)]       # axes-fraction positions of the examples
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
    ax.set_xlabel(f"PC 1 ({pca.explained_variance_ratio_[0]:.0%})"); ax.set_ylabel(f"PC 2 ({pca.explained_variance_ratio_[1]:.0%})")
    ax.set_xticks([]); ax.set_yticks([])
    ax.text(0.08, 0.86, cats[truth], transform=ax.transAxes, fontsize=11, color=BLUE, ha="center")
    rc = Z[y == 0].mean(0)                                                      # label next to the target region
    ax.annotate(cats[comp], rc, xytext=(18, 4), textcoords="offset points", fontsize=11, color=RED, va="center")
    for s in ax.spines.values(): s.set_visible(False)
    fig.savefig(Path(paper) / "figures" / "decision_space.pdf", bbox_inches="tight")
    out = Path("runs/RQ1/analysis"); out.mkdir(parents=True, exist_ok=True)
    fig.savefig(out / "decision_space.png", dpi=150, bbox_inches="tight")
    print(dict(n=int(keep.sum()), truth=cats[truth], comp=cats[comp], flips=int((y == 0).sum()),
               var=pca.explained_variance_ratio_.round(3).tolist(), F=F.round(2).tolist(), blue_in_red=int(((svm.predict(Z) == 0) & (y == 1)).sum()), red_in_blue=int(((svm.predict(Z) == 1) & (y == 0)).sum())))


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else "../6af72b4ebb77bd75e414baf7")
