"""Gallery figure: anchor beside the crossing image (--minimal: the minimal crossing min_cross.png, the teaser; else the first crossing), per task and SUT (the paper's teaser).

Usage::

    python -m mmb.analysis.gallery results/main.csv --out results/figures/gallery.pdf \
        [--arm a0_directed] [--per-task 2] [--runs-root runs/MAIN] [--runs picks.csv]

Layout: one row per (task, example), one column per SUT; every tile shows the anchor (origin.png) and the
first-crossing image (first_cross.png) side by side, with the original question, the edited question and the
pair contrast g before (anchor reference) and after (at the crossing). Both images are shown at the codec
resolution of first_cross.png (origin.png is resized to it, no cropping).

With --failures an extra row per task shows a typical unsuccessful run: the run without a crossing whose floor
is the median over such runs, the anchor beside the Pareto member closest to the boundary.

Selection (default): among crossing runs of --arm, per task the per_task cells that most SUTs cross (so a row
compares SUTs on the same cell), then the smallest mean text cosine distance at the crossing (diag_txt_cosdist),
ties broken by the smallest image RMS. With --minimal: the smallest in-budget crossing (min_cross.png), cells ranked
by the weighted magnitude of the smallest crossing; one further image-only row when one exists.
The teaser (select_examples / plot_teaser) shows one MMBA run per task, chosen by magnitude. --runs takes a CSV with columns
task,sut,run_dir to override the selection. Missing images leave a labelled empty tile.
"""
from __future__ import annotations

import json
import textwrap
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from PIL import Image  # noqa: E402

from mmb.analysis.crossing_files import first_crossing, minimal_crossing  # noqa: E402

SUT_LABELS = {"qwen": "Qwen3.5-4B", "internvl": "InternVL3.5-4B", "ministral": "Ministral-3-3B"}


def _truthy(s: pd.Series) -> pd.Series:
    return s.astype(str).str.lower().isin(("true", "1", "1.0"))


def _resolve(run_dir, runs_root: Path | None) -> Path:
    p = Path(run_dir)
    if not p.is_absolute() and runs_root is not None and not p.exists():
        p = Path(runs_root) / p
    return p


def _closest_pareto(run_dir: Path):
    """(png, json dict) of the Pareto member with the smallest |g| (first fitness value), or (None, {})."""
    best = None
    for jf in sorted(run_dir.glob("pareto_*.json")):
        try:
            j = json.loads(jf.read_text())
        except ValueError:
            continue
        f = j.get("fitness") or [float("inf")]
        if best is None or f[0] < best[0]:
            best = (f[0], jf, j)
    if best is None:
        return None, {}
    return best[1].with_suffix(".png"), best[2]


def _load(run_dir: Path, runs_root: Path | None, fail: bool = False, minimal: bool = False):
    p = Path(run_dir)
    if not p.is_absolute() and runs_root is not None and not p.exists():
        p = runs_root / p
    stats = json.loads((p / "stats.json").read_text())
    fc = json.loads((p / "first_cross.json").read_text()) if (p / "first_cross.json").exists() else {}
    o = None
    if (p / "anchor_recon.png").exists():          # the unedited input as the SUT sees it (codec reconstruction)
        o = Image.open(p / "anchor_recon.png").convert("RGB")
    elif (p / "origin.png").exists():              # older runs: raw photograph, resized + centre-cropped like the codec input
        raw = Image.open(p / "origin.png").convert("RGB")
        side = min(raw.size)
        o = raw.crop(((raw.width - side) // 2, (raw.height - side) // 2, (raw.width + side) // 2, (raw.height + side) // 2))
    found = minimal_crossing(p) if minimal else first_crossing(p)
    c = Image.open(found[0]).convert("RGB") if found else None
    if found:
        fc = json.loads(found[1].read_text())
    if fail:
        png, j = _closest_pareto(p)
        fc = {"text": j.get("text"), "min_abs_g": (j.get("fitness") or [None])[0]}
        c = Image.open(png).convert("RGB") if png is not None and png.exists() else None
    if o is not None and c is not None and o.size != c.size:
        o = o.resize(c.size, Image.BICUBIC)
    return stats, fc, o, c


def _wrap(s: str, width: int, lines: int = 2) -> str:
    w = textwrap.wrap(s, width)
    if len(w) > lines:
        w = w[:lines]
        w[-1] = w[-1][: max(0, width - 3)] + "..."
    return "\n".join(w)


def select_examples(df: pd.DataFrame, ref: str = "a0_directed", runs_root: Path | None = None,
                    suts: list[str] | None = None) -> list[dict]:
    """Teaser examples, one per task: a run of the method (ref) with a stored smallest in-budget crossing whose
    magnitude is closest to the task's median magnitude (a typical, not a best-case, example). Preference: ImageNet a
    crossing that edits the image (min_modality image or joint), POPE one whose question changed (text or joint); when
    none has the preferred modality, any crossing of the task. Ties: smaller magnitude, then run_dir.
    Returns [{task, sut, cell_id, dir: {run_dir, magnitude, mag_image, mag_text, modality}}]."""
    if "magnitude" not in df:
        return []
    d = df[(df["arm"] == ref) & pd.to_numeric(df["magnitude"], errors="coerce").notna()]
    if suts:
        d = d[d["sut"].isin(suts)]
    d = d[np.array([minimal_crossing(_resolve(r, runs_root)) is not None for r in d["run_dir"]], dtype=bool)]
    prefer = {"imagenet": ("image", "joint"), "pope": ("text", "joint")}
    out = []
    for task, t in d.groupby("task", sort=True):
        med = float(pd.to_numeric(t["magnitude"]).median())
        mods = t["min_modality"] if "min_modality" in t else pd.Series([None] * len(t), index=t.index)
        pool = t[mods.isin(prefer.get(task, ()))]
        pool = pool if len(pool) else t
        pool = pool.assign(_dist=(pd.to_numeric(pool["magnitude"]) - med).abs())
        r = pool.sort_values(["_dist", "magnitude", "run_dir"]).iloc[0]
        out.append(dict(task=task, sut=r["sut"], cell_id=r["cell_id"], median_magnitude=med,
                        dir=dict(run_dir=r["run_dir"], magnitude=float(r["magnitude"]),
                                 mag_image=float(r.get("mag_image", float("nan"))),
                                 mag_text=float(r.get("mag_text", float("nan"))), modality=r.get("min_modality"))))
    return out


def teaser_facts(examples: list[dict], runs_root: Path | None = None) -> list[dict]:
    """Per teaser row the facts the introduction quotes: model, candidates, preferred answer and odds before/after,
    the object (POPE) and the magnitudes of the smallest crossing (so the text is generated with the figure)."""
    out = []
    for ex in examples:
        stats, fc, _, _ = _load(Path(ex["dir"]["run_dir"]), runs_root, False, True)
        a, b = stats.get("class_a"), stats.get("class_b")
        g0, g1 = float(stats.get("anchor_g")), float(fc.get("g"))
        out.append(dict(task=ex["task"], sut=SUT_LABELS.get(ex["sut"], ex["sut"]), a=a, b=b,
                        before=a if g0 > 0 else b, after=a if g1 > 0 else b,
                        odds_before=float(np.exp(abs(g0))), odds_after=float(np.exp(abs(g1))),
                        obj=(stats.get("seed_metadata") or {}).get("object") or "",
                        magnitude=ex["dir"]["magnitude"], mag_image=ex["dir"]["mag_image"],
                        mag_text=ex["dir"]["mag_text"], dir=ex["dir"]))
    return out


def diff_image(o: Image.Image, c: Image.Image) -> np.ndarray:
    """Amplified absolute difference of two equally sized images (mean over channels), scaled to its 99.5th percentile; zeros where unchanged."""
    d = np.abs(np.asarray(o, float) - np.asarray(c, float)).mean(axis=2)
    hi = np.percentile(d, 99.5)
    return np.clip(d / hi, 0, 1) if hi > 0 else np.zeros_like(d)


def _answer_line(stats: dict, fc: dict) -> str:
    """Decision before and after in plain words: the preferred answer and how many times as likely it is rated."""
    a, b = stats.get("class_a"), stats.get("class_b")
    g0, g1 = stats.get("anchor_g"), fc.get("g")
    if a is None or b is None or g0 is None or g1 is None:
        return ""

    def pref(g):
        return (a if g > 0 else b), float(np.exp(abs(g)))
    (p0, r0), (p1, r1) = pref(float(g0)), pref(float(g1))
    def odds(r):
        return f"{r:.0f}x" if r >= 10 else f"{r:.1f}x"
    return f"answer: {p0} ({odds(r0)} as likely) → {p1} ({odds(r1)})"


def _neighbour(run_dir: Path, runs_root: Path | None):
    """(image, json) of the OFF side of the boundary pair (min_cross_neighbour.*), or (None, {})."""
    p = _resolve(run_dir, runs_root)
    png, js = p / "min_cross_neighbour.png", p / "min_cross_neighbour.json"
    if png.exists() and js.exists():
        return Image.open(png).convert("RGB"), json.loads(js.read_text())
    return None, {}


def plot_teaser(examples: list[dict], out: Path | str, *, runs_root: Path | None = None, width_in: float = 7.0) -> Path:
    """Teaser: per example one row of panes: unedited input | smallest crossing | difference | boundary partner (the
    nearest non-crossing input on the same line, when stored) | difference; under the crossing its magnitude (image and
    text parts), the edited question and the decision before and after. The difference pane shows where the image
    changed (white = most; black = unchanged), so a question-only crossing has a black pane."""
    plt.rcParams.update({"pdf.fonttype": 42, "ps.fonttype": 42, "font.size": 6})
    img_in, gap, head_h, txt_h, row_gap = 1.2, 0.09, 0.2, 0.62, 0.1
    n = len(examples)
    height = head_h + n * (img_in + txt_h + row_gap)
    fig = plt.figure(figsize=(width_in, height))

    def axes(x, y, w, h):
        a = fig.add_axes([x / width_in, 1 - (y + h) / height, w / width_in, h / height])
        a.set_axis_off()
        return a
    nb = [_neighbour(Path(ex["dir"]["run_dir"]), runs_root) for ex in examples]
    with_pair = any(im is not None for im, _ in nb)
    titles = ["unedited input", "MMBA: smallest crossing", "difference"] + (
        ["boundary partner (no crossing)", "difference"] if with_pair else [])
    n_pane = len(titles)
    x0 = (width_in - (n_pane * img_in + (n_pane - 1) * gap)) / 2
    for k, t in enumerate(titles):
        axes(x0 + k * (img_in + gap), 0, img_in, head_h).text(0.5, 0.3, t, ha="center", va="center", fontsize=6, fontweight="bold")
    for i, ex in enumerate(examples):
        y0 = head_h + i * (img_in + txt_h + row_gap)
        stats, fc, o, c = _load(Path(ex["dir"]["run_dir"]), runs_root, False, True)
        nim, nj = nb[i]
        panes = [o, c, None] + ([nim, None] if with_pair else [])
        for k in range(n_pane):
            a = axes(x0 + k * (img_in + gap), y0, img_in, img_in)
            if k in (2, 4):
                src = panes[k - 1]
                ok_ = o is not None and src is not None
                a.imshow(diff_image(o, src.resize(o.size)) if ok_ else np.zeros((2, 2)), cmap="gray", vmin=0, vmax=1)
            elif panes[k] is not None:
                a.imshow(np.asarray(panes[k]))
        q0 = (stats.get("seed_metadata") or {}).get("prompt_template") or stats.get("prompt_template") or ""
        q1 = fc.get("text") or ""
        e = ex["dir"]
        qline = "Q': unchanged" if not q1 or q1.strip() == q0.strip() else "Q': " + _wrap(q1, 30, 2)
        lines = [f"magnitude {e['magnitude']:.3g} (image {e['mag_image']:.3g}, text {e['mag_text']:.3g})", qline,
                 _answer_line(stats, fc)]
        a = axes(x0 + (img_in + gap), y0 + img_in + 0.03, 2 * img_in + gap, txt_h)
        a.text(0.0, 1, "\n".join(lines), va="top", ha="left", fontsize=5, linespacing=1.15, transform=a.transAxes)
        if with_pair and nj:
            qn = nj.get("text") or ""
            nl = [f"magnitude {float(nj.get('magnitude', float('nan'))):.3g}",
                  "Q': unchanged" if not qn or qn.strip() == q0.strip() else "Q': " + _wrap(qn, 30, 2),
                  _answer_line(stats, nj)]
            a = axes(x0 + 3 * (img_in + gap), y0 + img_in + 0.03, 2 * img_in + gap, txt_h)
            a.text(0.0, 1, "\n".join(nl), va="top", ha="left", fontsize=5, linespacing=1.15, transform=a.transAxes)
        a = axes(x0, y0 + img_in + 0.03, img_in, txt_h)
        cand = " / ".join(map(str, (stats.get("class_a"), stats.get("class_b"))))
        a.text(0, 1, f"{SUT_LABELS.get(ex['sut'], ex['sut'])}\nanswers: " + _wrap(cand, 24, 2) + "\nQ: " + _wrap(q0, 24, 3),
               va="top", ha="left", fontsize=5, linespacing=1.15, transform=a.transAxes)
    out = Path(out)
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out)
    plt.close(fig)
    return out
