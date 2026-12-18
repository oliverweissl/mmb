"""Checks for the fourth review (CPU only; ConvNeXt is run on the CPU on the 192 ImageNet seed reconstructions).

F4 image-oracle accuracy on the seeds: ConvNeXt-Base on the 192 ImageNet seeds (as analysis/oracles.py: 1000-way
   probabilities summed into the 16 categories, valid if the true category ranks first), OWLv2 on POPE from
   oracles_pope_calibration.json; share of failures kept on the RQ3 base (image oracle right on the seed).
F5 Cochran's Q over the three models on matched seeds (failure yes/no per seed), per task; McNemar per model pair.
F6 generated answers of the scored failures: the truth / the scored wrong answer / another candidate / outside the labels.
F8 POPE flip direction (truth Yes -> No, or No -> Yes) per model and class.
F9 RQ0 effectiveness per model and task at the selected weights (w_img 2.875 image-only, w_txt 1.25 text-only).

  PYTHONPATH=. python analysis/review4.py [f4 f5 f6 f8 f9]
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, "analysis")
from rq1 import OUT, ROOT  # noqa: E402

W_IMG, W_TXT = 2.875, 1.25
pd.set_option("display.width", 250); pd.set_option("display.max_columns", 30)


def f4() -> None:
    import torch
    import torchvision.models as tvm
    from PIL import Image
    print("\n=== F4 image oracles on the seeds")
    runs = pd.read_csv(OUT / "runs.csv")
    im = runs[runs.task == "imagenet"].drop_duplicates("item")
    cats = json.loads(Path("study/seeds/geirhos16.json").read_text())
    names = list(cats)
    M = torch.zeros(1000, len(names))
    for j, c in enumerate(names):
        M[cats[c], j] = 1
    w = tvm.ConvNeXt_Base_Weights.IMAGENET1K_V1
    net, tf = tvm.convnext_base(weights=w).eval(), w.transforms()
    ok = []
    with torch.no_grad():
        for r in im.itertuples():
            p = net(tf(Image.open(Path(r.run) / "anchor_recon.png").convert("RGB")).unsqueeze(0)).softmax(-1)[0]
            ok.append(names[int((p @ M).argmax())] == r.truth)
    print(f"ConvNeXt on the {len(im)} ImageNet seed reconstructions: {sum(ok)}/{len(ok)} = {100 * np.mean(ok):.1f}% top-1 (16-way)")
    print("OWLv2 POPE calibration:", json.loads((OUT / "oracles_pope_calibration.json").read_text()))
    o = pd.read_csv(OUT / "oracles.csv")
    keep = o.groupby(["task", "sut"]).img_seed_top1.agg(lambda x: x.astype(str).str.lower().eq("true").mean())
    print("failures kept on the RQ3 base (%):", (100 * keep).round(1).to_dict(), "n:", o.groupby(["task", "sut"]).size().to_dict())


def f5() -> None:
    from statsmodels.stats.contingency_tables import cochrans_q, mcnemar
    print("\n=== F5 Cochran's Q on matched seeds (failure found per seed and model)")
    runs = pd.read_csv(OUT / "runs.csv")
    for t, g in runs.groupby("task"):
        X = g.pivot_table(index="item", columns="sut", values="found", aggfunc="first").astype(int)
        q = cochrans_q(X.to_numpy())
        print(t, "seeds", len(X), "rates", X.mean().round(3).to_dict(), f"Q = {q.statistic:.2f}, df = {q.df}, p = {q.pvalue:.4f}")
        cols = list(X.columns)
        for i in range(3):
            for j in range(i + 1, 3):
                a, b = X[cols[i]], X[cols[j]]
                tab = [[int(((a == 1) & (b == 1)).sum()), int(((a == 1) & (b == 0)).sum())],
                       [int(((a == 0) & (b == 1)).sum()), int(((a == 0) & (b == 0)).sum())]]
                print(f"   McNemar exact {cols[i]} vs {cols[j]}: discordant {tab[0][1]}/{tab[1][0]}, p = {mcnemar(tab, exact=True).pvalue:.4f}")


def f6() -> None:
    print("\n=== F6 generated answer of the scored failures")
    g = pd.read_csv(OUT / "generation.csv")
    out = np.where(g.other_fail, "outside the labels",
                   np.where(g.map_fail == g.truth, "truth",
                            np.where(g.map_fail == g.score_fail, "scored wrong answer", "other candidate")))
    g["gen"] = out
    print(pd.crosstab([g.task, g.source], g.gen, margins=True).to_string())
    print("examples outside the labels:", g[g.other_fail].gen_fail.head(4).tolist())


def f8() -> None:
    print("\n=== F8 POPE flip direction (truth of the seed; the failure answers the other)")
    f = pd.read_csv(OUT / "failures.csv")
    p = f[f.task == "pope"]
    t = pd.crosstab([p.sut, p.cls], p.truth.map({"Yes": "yes->no (misses object)", "No": "no->yes (hallucinates)"}))
    t["% no->yes"] = (100 * t.iloc[:, 0] / t.sum(axis=1)).round()
    print(t.to_string())
    runs = pd.read_csv(OUT / "runs.csv")
    r = runs[runs.task == "pope"]
    print("failure rate by seed truth (% of 96 seeds):", (100 * r.groupby(["sut", "truth"]).found.mean()).round().to_dict())


def f9() -> None:
    import rq0
    print("\n=== F9 RQ0 effectiveness at the selected weights (median [IQR] over the 5 inputs; mean)")
    im, tx = rq0.load(rq0.IMAGE_ROOT, "image"), rq0.load(rq0.TEXT_ROOT, "text")
    for name, d, w in (("image-only", im, W_IMG), ("text-only", tx, W_TXT)):
        d = d[np.isclose(d.weight, w)]
        s = d.groupby(["task", "sut"]).eff.describe()[["count", "25%", "50%", "75%", "mean"]].round(3)
        print(name, f"w = {w}, n runs = {len(d)}, overall median {d.eff.median():.3f}, mean {d.eff.mean():.3f}")
        print(s.to_string())
        print("  flipped (eff > 0.5) per task x model:", d.groupby(["task", "sut"]).eff.apply(lambda x: int((x > 0.5).sum())).to_dict())


def main() -> None:
    sys.path.insert(0, "study/remedy")
    from remedy import avoid_bad_cpus
    avoid_bad_cpus()
    for q in sys.argv[1:] or ["f4", "f5", "f6", "f8", "f9"]:
        globals()[q]()


if __name__ == "__main__":
    main()
