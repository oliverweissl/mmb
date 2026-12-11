"""Shared figure style: every analysis figure typesets its text with LaTeX in
the paper's font (Linux Libertine, as in acmart)."""
import os
from pathlib import Path
import matplotlib

_TINYTEX = Path.home() / ".TinyTeX" / "bin" / "x86_64-linux"
if _TINYTEX.is_dir() and str(_TINYTEX) not in os.environ.get("PATH", ""):
    os.environ["PATH"] = f"{_TINYTEX}{os.pathsep}{os.environ.get('PATH', '')}"

matplotlib.rcParams.update({
    "text.usetex": True,
    "font.family": "serif",
    "text.latex.preamble": r"\usepackage[T1]{fontenc}\usepackage{libertine}\usepackage[libertine]{newtxmath}\usepackage{amsmath}",
})

_SPECIAL = {"\\": r"\textbackslash{}", "&": r"\&", "%": r"\%", "$": r"\$", "#": r"\#", "_": r"\_",
            "{": r"\{", "}": r"\}", "~": r"\textasciitilde{}", "^": r"\textasciicircum{}"}


def tex_escape(s: str) -> str:
    """Escape LaTeX specials; drop zero-width characters (invisible anyway)."""
    s = "".join(ch for ch in s if ch not in "​‌‍⁠﻿")
    return "".join(_SPECIAL.get(ch, ch) for ch in s)
