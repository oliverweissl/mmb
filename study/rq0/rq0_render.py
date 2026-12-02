"""Render-only comparison of image blocks for the paper (2026-12-02): the colour block (dct) against cellrand + snap to
live codewords, on RQ0 held-out inputs, one fixed genotype (uniform [-1, 1], seed 0) at several weights.
Usage: python study/rq0/rq0_render.py <out.pdf>"""
import os
import sys
from pathlib import Path

import matplotlib
import numpy as np
import yaml
from PIL import Image

matplotlib.use("Agg")
import matplotlib.pyplot as plt

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from mmb.manipulators.image.config import ImageConfig
from mmb.manipulators.image.latent import LatentImageConfig, LatentImageManipulator

VARIANTS = [("dct", False, "colour block"), ("cellrand", True, "cellrand + snap")]
WS = [1, 2, 3, 5]


def main(out: str) -> None:
    inp = yaml.safe_load((Path(__file__).with_name("inputs.yaml")).read_text())
    imgs = [inp["imagenet"]["items"][i]["image"] for i in (0, 3)] + [inp["pope"]["items"][i]["image"] for i in (0, 3)]
    g = np.random.default_rng(0).uniform(-1, 1, 16)
    base = LatentImageManipulator.from_config("cuda", ImageConfig())
    rows = len(imgs) * len(VARIANTS)
    fig, ax = plt.subplots(rows, len(WS) + 1, figsize=(1.25 * (len(WS) + 1), 1.3 * rows))
    r = 0
    for f in imgs:
        for basis, snap, label in VARIANTS:
            for j, w in enumerate(WS):
                m = LatentImageManipulator(base._model, LatentImageConfig(basis=basis, w_img=w, snap=snap), device="cuda")
                ctx = m.prepare(Image.open(os.path.expanduser(f)))
                if j == 0:
                    ax[r, 0].imshow(ctx.reconstruction)
                    ax[r, 0].set_ylabel(label, fontsize=5)
                z = m.latents(ctx, g[None])
                ax[r, j + 1].imshow(m._decode(z)[0])
                if r == 0:
                    ax[r, j + 1].set_title(f"w = {w}", fontsize=6)
            r += 1
    ax[0, 0].set_title("seed", fontsize=6)
    for a in ax.ravel():
        a.set_xticks([]); a.set_yticks([])
    fig.tight_layout(pad=0.2)
    fig.savefig(out, bbox_inches="tight", dpi=200)


if __name__ == "__main__":
    main(sys.argv[1])
