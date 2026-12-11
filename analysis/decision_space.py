"""Decision-space figure: the image part and the question part of one failing
corruption span a plane (mu_img, mu_txt) in [0,1]^2 around the seed.  The four
corners are the seed, the image part alone, the question part alone and both
(the commutation square of stage 2).  The margin g is known at the corners and
at the bisection points of stage 1 (diagonal) and stage 2 (edges); the
decision boundary g = 0 is approximated by a thin-plate RBF through them.
DRAFT for the authors' feedback."""
import json, sys, textwrap
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.offsetbox import OffsetImage, AnnotationBbox
from PIL import Image
from scipy.interpolate import RBFInterpolator

RUN = Path("runs/RQ1/runs/pope/internvl/RQ1_pope_internvl_seed_124_1796743923")


def points(run):
    s2 = json.loads((run / "stage2_isolation.json").read_text())
    bp = json.loads((run / "stage1_boundary_pair.json").read_text())
    P = [((0, 0), s2["g0"]), ((1, 0), s2["g_img"]), ((0, 1), s2["g_txt"]), ((1, 1), s2["g_both"])]
    r = bp["lam_off"] / bp["lam_on"]                      # stage-1 common-scale bisection: the diagonal
    P.append(((r, r), bp["off"]["g"]))
    for b in s2["bisections"]:                            # stage-2 per-part bisection: the edges
        for side in ("on", "off"):
            mu = b["mu_" + side]
            xy = (mu, 1.0) if b["part"] == "image" else (1.0, mu)
            if b["other"] == "zero":
                xy = (mu, 0.0) if b["part"] == "image" else (0.0, mu)
            P.append((xy, b[side]["g"]))
    return s2, bp, P


def main(paper):
    s2, bp, P = points(RUN)
    stats = json.loads((RUN / "stats.json").read_text())
    truth, other = stats.get("pair", ["Yes", "No"])[:2] if "pair" in stats else ("Yes", "No")
    X = np.array([p for p, _ in P], float); y = np.array([g for _, g in P], float)
    f = RBFInterpolator(X, y, kernel="thin_plate_spline", smoothing=0.0)
    u = np.linspace(0.0, 1.0, 300); U, V = np.meshgrid(u, u)
    G = f(np.c_[U.ravel(), V.ravel()]).reshape(U.shape)

    fig = plt.figure(figsize=(7.2, 6.4))
    ax = fig.add_axes([0.27, 0.24, 0.46, 0.46 * 7.2 / 6.4])
    ax.contourf(U, V, G, levels=[-1e9, 0, 1e9], colors=["#f4c7c3", "#cfe2f3"], alpha=0.9)
    ax.contour(U, V, G, levels=[0], colors="k", linewidths=1.6, linestyles="--")
    ax.scatter(X[4:, 0], X[4:, 1], s=10, c=np.where(y[4:] < 0, "#b3261e", "#1a5fb4"), zorder=4, label="bisection points")
    C = {"seed": (0, 0), "image": (1, 0), "question": (0, 1), "both": (1, 1)}
    kw = dict(arrowstyle="-|>", lw=1.4, color="0.2", shrinkA=7, shrinkB=7, mutation_scale=12)
    for a, b, t, xy, rot in [("seed", "image", "+ image part", (0.5, -0.07), 0),
                             ("seed", "question", "+ question part", (-0.08, 0.5), 90),
                             ("question", "both", "+ image part", (0.5, 1.035), 0),
                             ("image", "both", "+ question part", (1.035, 0.5), 90)]:
        ax.annotate("", C[b], C[a], arrowprops=kw)
        ax.text(*xy, t, ha="center", va="center", rotation=rot, fontsize=8, color="0.25")
    for k, (cx, cy) in C.items():
        g = {"seed": s2["g0"], "image": s2["g_img"], "question": s2["g_txt"], "both": s2["g_both"]}[k]
        ax.scatter([cx], [cy], s=60, c="#b3261e" if g < 0 else "#1a5fb4", edgecolor="k", zorder=5)
    ax.set_xlim(-0.12, 1.12); ax.set_ylim(-0.12, 1.12)
    ax.set_xlabel(r"image part scale $\mu_\mathrm{img}$"); ax.set_ylabel(r"question part scale $\mu_\mathrm{txt}$")
    ax.text(0.3, 0.35, f"answer {truth}\n$g>0$", ha="center", fontsize=9, color="#1a5fb4")
    ax.text(0.80, 0.93, f"answer {other}\n$g<0$", ha="right", va="top", fontsize=9, color="#b3261e")
    ax.set_box_aspect(1)

    orig = Image.open(RUN / "origin.png").convert("RGB"); on = Image.open(RUN / "stage1_on.png").convert("RGB")
    seedq = s2["seed_question"]; q = s2["question_txt"]
    tiles = {"seed": (orig, seedq, s2["g0"], (0.15, 0.10)), "image": (on, seedq, s2["g_img"], (0.85, 0.10)),
             "question": (orig, q, s2["g_txt"], (0.15, 0.68)), "both": (on, q, s2["g_both"], (0.85, 0.68))}
    for k, (im, qq, g, (fx, fy)) in tiles.items():
        a = fig.add_axes([fx - 0.08, fy, 0.16, 0.16 * 7.2 / 6.4]); a.imshow(im.resize((160, 160))); a.set_xticks([]); a.set_yticks([])
        for s in a.spines.values(): s.set_edgecolor("#b3261e" if g < 0 else "#1a5fb4"); s.set_linewidth(2)
        a.set_title(k, fontsize=9, pad=2)
        fig.text(fx, fy - 0.01, "\n".join(textwrap.wrap(repr(qq)[1:-1], 22)) + f"\n$g={g:.2f}$", ha="center", va="top", fontsize=7, family="monospace")
    fig.savefig(Path(paper) / "figures" / "decision_space.pdf", bbox_inches="tight")
    out = Path("runs/RQ1/analysis"); out.mkdir(parents=True, exist_ok=True)
    fig.savefig(out / "decision_space.png", dpi=150, bbox_inches="tight")
    print(dict(points=len(P), truth=truth, other=other, g=[s2[k] for k in ("g0", "g_img", "g_txt", "g_both")]))


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else "../6af72b4ebb77bd75e414baf7")
