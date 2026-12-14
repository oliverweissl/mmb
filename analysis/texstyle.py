"""Shared figure style: every analysis figure typesets its text with LaTeX in
the paper's font (Linux Libertine, as in acmart)."""
import os
from pathlib import Path
import matplotlib
import numpy as np

_TINYTEX = Path.home() / ".TinyTeX" / "bin" / "x86_64-linux"
if _TINYTEX.is_dir() and str(_TINYTEX) not in os.environ.get("PATH", ""):
    os.environ["PATH"] = f"{_TINYTEX}{os.pathsep}{os.environ.get('PATH', '')}"

matplotlib.rcParams.update({
    "text.usetex": True,
    "font.family": "serif",
    "text.latex.preamble": r"\usepackage[T1]{fontenc}\usepackage{libertine}\usepackage[libertine]{newtxmath}\usepackage{amsmath}",
})

# ------------------------------------------------------------------ one look for every figure of the paper
# Black, white and grey carry everything that has no meaning of its own (axes, reference lines, regions, ranges).
# Colour is used for three things only, always with the same meaning:
#   WRONG           a wrong answer of the model (badge, frame, point);
#   CLASS[...]      the failure class (image-driven, text-driven, joint); also the modality in RQ0 (image, question);
#   (nothing else)  correct answers, seeds and all other content are black/grey.
INK = "#1a1a1a"          # text, outlines, data in single-series plots
DARK = "#4d4d4d"         # correct answer badges, emphasised grey data
MID = "#8c8c8c"          # secondary data, dashed reference lines
LIGHT = "#cfcfcf"        # faded data, grid
REGION = "#ececec"       # shaded regions (competitor's side of a boundary, "part alone flips")
WRONG = "#b2182b"        # wrong answer
CLASS = {"image": "#2166ac", "text": "#e08214", "joint": "#7b3294"}   # blue / orange / purple (colour-blind safe)
# continuous values in a matrix (heatmaps): one sequential heat scale, light = low, dark red = high
HEAT = matplotlib.colors.LinearSegmentedColormap.from_list("heat", matplotlib.colormaps["YlOrRd"](np.linspace(0.05, 0.8, 256)))

matplotlib.rcParams.update({
    "font.size": 8, "axes.titlesize": 9, "axes.labelsize": 8, "xtick.labelsize": 7, "ytick.labelsize": 7,
    "legend.fontsize": 7.5, "legend.frameon": False,
    "axes.edgecolor": INK, "axes.labelcolor": INK, "xtick.color": INK, "ytick.color": INK, "text.color": INK,
    "axes.spines.top": False, "axes.spines.right": False, "axes.linewidth": 0.6,
    "xtick.major.width": 0.6, "ytick.major.width": 0.6, "lines.linewidth": 1.0,
    "grid.color": LIGHT, "grid.linewidth": 0.4,
})


def badge(ax, x, y, answer: str, wrong: bool, transform=None, size: float = 8):
    """The model's answer as a small badge: red if wrong, dark grey if correct."""
    ax.text(x, y, r"\textbf{" + answer + "}", transform=transform or ax.transAxes, ha="left", va="top", fontsize=size,
            color="white", bbox=dict(boxstyle="round,pad=0.22", lw=0, fc=WRONG if wrong else DARK))


def frame(ax, wrong: bool):
    """Thin grey frame for an input answered correctly, thick red frame for one answered wrongly."""
    for sp in ax.spines.values():
        sp.set_visible(True); sp.set_color(WRONG if wrong else MID); sp.set_linewidth(2.0 if wrong else 0.6)


_SPECIAL = {"\\": r"\textbackslash{}", "&": r"\&", "%": r"\%", "$": r"\$", "#": r"\#", "_": r"\_",
            "{": r"\{", "}": r"\}", "~": r"\textasciitilde{}", "^": r"\textasciicircum{}"}


def tex_escape(s: str) -> str:
    """Escape LaTeX specials; drop zero-width characters (invisible anyway)."""
    s = "".join(ch for ch in s if ch not in "​‌‍⁠﻿")
    return "".join(_SPECIAL.get(ch, ch) for ch in s)
