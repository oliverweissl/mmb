"""Stage 2: modality-level delta debugging of a stage-1 failure (runs after the search, outside its budget).

Stage 1 treats image + question as one unit; stage 2 separates them. From the stage-1 failure x at lambda*:
score the image part alone (text block at strength 0) and the text part alone (image block at strength 0) on the clean
seed and classify the failure:

  image      image part alone fails, text part alone does not
  text       text part alone fails, image part alone does not
  redundant  each part alone fails
  joint      neither part alone fails (only together)

with the margins g_img, g_txt, g_both = g(x), g0 = g(seed) and the interaction
(g0 - g_both) - ((g0 - g_img) + (g0 - g_txt)) (0: the parts' margin drops add up). Then each responsible part's strength
mu is bisected to its flip strength (to eps): image / text / redundant, each failing part alone (other part at 0);
joint, each part with the other fixed at its stage-1 strength. A bisection keeps both witnesses (on: weakest failing mu,
off: strongest passing mu below it), and both are re-scored alone at the end. Every score is canonical (one candidate
rendered and scored alone).
"""
from __future__ import annotations

from typing import Callable

import numpy as np

from mmb.optimizers.genotype import IMAGE, TEXT, GenotypeSpace

Score = Callable[[np.ndarray, str], np.ndarray]   # (genotypes (n, d), stage label) -> K-way margins g (n,)
OTHER = {IMAGE: TEXT, TEXT: IMAGE}


def classify(fail_img: bool, fail_txt: bool) -> str:
    return "redundant" if fail_img and fail_txt else IMAGE if fail_img else TEXT if fail_txt else "joint"


def bisect_part(score: Score, space: GenotypeSpace, base: np.ndarray, part: str, g_lo: float, g_hi: float,
                eps: float, tau: float, stage: str) -> dict:
    """Bisect mu in [0, 1] on scale_block(base, mu, part): mu 0 passes (g_lo), mu 1 fails (g_hi)."""
    lo, hi = 0.0, 1.0
    calls = 0
    while hi - lo > eps:
        mid = 0.5 * (lo + hi)
        g = float(score(space.scale_block(base, mid, part)[None], stage)[0])
        calls += 1
        if g < -tau:
            hi, g_hi = mid, g
        else:
            lo, g_lo = mid, g
    on, off = space.scale_block(base, hi, part), space.scale_block(base, lo, part)
    g_on, g_off = (float(v) for v in score(np.stack([on, off]), f"{stage}_witness"))
    return {"mu_on": hi, "mu_off": lo, "gap": hi - lo, "calls": calls + 2,
            "confirmed": bool(g_on < -tau and not g_off < -tau),
            "on": {"g": g_on, "g_bisection": g_hi, "genotype": on.tolist()},
            "off": {"g": g_off, "g_bisection": g_lo, "genotype": off.tolist()}}


def isolate(score: Score, space: GenotypeSpace, x: np.ndarray, g0: float, eps: float = 1e-3,
            tau: float = 0.0) -> dict:
    """Class, margins and per-part witnesses of the stage-1 failure x (g0: margin of the clean seed)."""
    x = np.asarray(x, dtype=np.float64)
    x_img, x_txt = space.scale_block(x, 0.0, TEXT), space.scale_block(x, 0.0, IMAGE)
    g_img, g_txt, g_both = (float(v) for v in score(np.stack([x_img, x_txt, x]), "stage2_classify"))
    fails = lambda g: g < -tau  # noqa: E731
    cls = classify(fails(g_img), fails(g_txt))
    out = {"class": cls, "g0": g0, "g_img": g_img, "g_txt": g_txt, "g_both": g_both,
           "fail_img": fails(g_img), "fail_txt": fails(g_txt), "fail_both": fails(g_both),
           "interaction": (g0 - g_both) - ((g0 - g_img) + (g0 - g_txt)), "eps": eps, "tau": tau,
           "genotype": x.tolist(), "bisections": []}
    if cls == "joint" and not fails(g_both):   # the stage-1 failure did not reproduce: nothing to isolate
        out["class"] = "unconfirmed"
        return out
    alone = {IMAGE: (x_img, g_img), TEXT: (x_txt, g_txt)}
    if cls == "joint":                          # each part with the other fixed; mu 0 = the other part alone
        jobs = [(p, "fixed", x, alone[OTHER[p]][1], g_both) for p in (IMAGE, TEXT)]
    else:                                       # each failing part alone; mu 0 = the clean seed
        jobs = [(p, "zero", alone[p][0], g0, alone[p][1]) for p in (IMAGE, TEXT)
                if cls in (p, "redundant")]
    for part, other, base, g_lo, g_hi in jobs:
        if space.block(part).stop <= space.block(part).start:
            continue
        b = bisect_part(score, space, base, part, g_lo, g_hi, eps, tau, f"stage2_bisect_{part}_{other}")
        out["bisections"].append({"part": part, "other": other, **b})
    return out
