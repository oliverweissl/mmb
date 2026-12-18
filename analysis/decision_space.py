"""Decision-space figure: a 2-D PCA projection of the SUT's decision
space for one run.  Every scored input of the run is one point: its vector of
candidate log-probabilities (log-softmax over the K candidates), coloured by the
predicted answer (limited to the true answer and its competitor).  The decision
boundary is approximated by 200 decision trees, each the shallowest tree that
separates the answers exactly on a random rotation of the projection; their
averaged vote gives a fine, almost curved boundary, and no scored input lies on
the wrong side of it.  The region of the competitor is
shaded.  The four inputs of the stage-2 square (seed, image part
alone, question part alone, both) are marked, joined by the arrows of the
square, and point to their examples."""
import json, sys, textwrap
from pathlib import Path
import numpy as np, pandas as pd
import matplotlib
from texstyle import tex_escape, DARK, WRONG, REGION, INK, MID
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.offsetbox import OffsetImage, AnnotationBbox, VPacker, HPacker, TextArea
from PIL import Image
from sklearn.decomposition import PCA
from sklearn.tree import DecisionTreeClassifier

RUN = Path("runs/RQ1/runs/imagenet/internvl/RQ1_imagenet_internvl_seed_90_1796675913")   # cat -> dog, image-driven
BLUE, RED = DARK, WRONG          # correct answer in grey, wrong answer in red (texstyle palette)


def rotated_trees(Z, y, n=200, seed=0):
    """Shallowest exact decision tree on each of n random rotations of the plane."""
    out = []
    for th in np.random.default_rng(seed).uniform(0, np.pi / 2, n):
        Rm = np.array([[np.cos(th), -np.sin(th)], [np.sin(th), np.cos(th)]])
        for depth in range(1, 30):
            t = DecisionTreeClassifier(max_depth=depth, random_state=0).fit(Z @ Rm, y)
            if (t.predict(Z @ Rm) == y).all():
                out.append((Rm, t)); break
    return out


def vote(trees, P):
    return np.mean([t.predict(P @ Rm) for Rm, t in trees], axis=0)


def lsm(L):
    L = np.asarray(L, float)
    return L - np.logaddexp.reduce(L, axis=1, keepdims=True)


def main(paper, run=RUN):
    RUN = Path(run)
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
    trees = rotated_trees(Z, y)

    fig, ax = plt.subplots(figsize=(7.0, 2.7))                               # banner
    core = np.r_[np.percentile(Z, [1, 99], axis=0), F]                      # the bulk of the scored inputs and the square
    span = core.max(0) - core.min(0)
    lo, hi = core.min(0) - np.array([0.35, 0.12]) * span, core.max(0) + np.array([0.65, 0.12]) * span
    assert ((vote(trees, Z) >= 0.5) == (y == 1)).all(), "no scored input may lie on the wrong side"
    U, V = np.meshgrid(np.linspace(lo[0], hi[0], 500), np.linspace(lo[1], hi[1], 500))
    D = vote(trees, np.c_[U.ravel(), V.ravel()]).reshape(U.shape)
    ax.contourf(U, V, D, levels=[-0.5, 0.5], colors=[REGION])
    ax.contour(U, V, D, levels=[0.5], colors=INK, linewidths=1.0, linestyles="--")
    ax.scatter(Z[y == 1, 0], Z[y == 1, 1], s=6, c=BLUE, alpha=0.25, lw=0, label=f"answer {cats[truth]}")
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
    offs = [(-80, 5), (-75, 25), (80, -10), (95, 0)]                      # offsets (points) of the examples from their inputs
    for i in range(4):
        parts = [TextArea(r"\textbf{" + names[i] + "}", textprops=dict(fontsize=9))]
        if names[i] != "text":
            parts.append(OffsetImage(np.asarray(ex[i][0]), zoom=0.45))
        if names[i] != "image":
            lines = r"\\".join(r"\texttt{" + tex_escape(l) + "}" for l in textwrap.wrap(ex[i][1], 24))
            parts.append(TextArea(r"\shortstack[l]{" + lines + "}", textprops=dict(fontsize=7, backgroundcolor="white")))
        box = VPacker(children=parts, align="center", pad=2, sep=3)          # label, image, question underneath
        ab = AnnotationBbox(box, F[i], xybox=offs[i], xycoords="data", boxcoords="offset points",
                            frameon=False,
                            arrowprops=dict(arrowstyle="<-", color=MID, lw=0.8, shrinkA=0, shrinkB=6))
        ax.add_artist(ab)
    ax.set_xlim(lo[0], hi[0]); ax.set_ylim(lo[1], hi[1])
    ax.set_xticks([]); ax.set_yticks([])
    # class names in the upper corners: true class on its side (left), competitor on its side (right)
    ax.text(0.01, 0.99, cats[truth], transform=ax.transAxes, fontsize=11, color=BLUE, ha="left", va="top")
    ax.text(0.99, 0.99, cats[comp], transform=ax.transAxes, fontsize=11, color=RED, ha="right", va="top")
    for s in ax.spines.values(): s.set_visible(False)
    fig.savefig(Path(paper) / "figures" / "decision_space.pdf", bbox_inches="tight")
    out = Path("runs/RQ1/analysis"); out.mkdir(parents=True, exist_ok=True)
    fig.savefig(out / "decision_space.png", dpi=150, bbox_inches="tight")
    print(dict(n=int(keep.sum()), truth=cats[truth], comp=cats[comp], flips=int((y == 0).sum()),
               F=F.round(2).tolist()))


if __name__ == "__main__":
    main(*(sys.argv[1:] or ["../6af72b4ebb77bd75e414baf7"]))
