"""RQ1 tables and figure from the RQ1.sh runs (runs/RQ1/runs/<task>/<sut>/<run>/).

Boundary table (one row per model x task): attack success rate (ASR: runs whose stage-1 search found a confirmed boundary
pair, Wilson 95% CI); distance of the failing boundary input to the seed, for the image against the original photo
(resized and centre-cropped to the codec resolution, as the manipulator does) and against the codec reconstruction of the
seed (MS-SSIM, RMSE in [0, 1] pixels), for the question against the seed question (chrF++, Levenshtein characters);
distance between the failing and the non-failing input of the boundary pair (same measures); equilibrium: |g| of both
sides of the pair (nats; 0 = the two answers tie).
Efficiency table: runtime per run, SUT evaluations per run (search + stage-1 extra calls), evaluations until the first
failure, and the aggressiveness of each modality at the failing boundary input: the L2 norm of its genes divided by the
largest possible norm (all genes at their bound), 0..1.
Figure: seed margin g0 of the inputs with and without a found boundary pair, per model x task.

  PYTHONPATH=. python analysis/rq1.py [paper dir]   # per-run cache runs/RQ1/analysis/runs.csv
"""
from __future__ import annotations

import glob
import json
import sys
from pathlib import Path

import matplotlib
import texstyle  # noqa: F401  (LaTeX text in all figures)
import numpy as np
import pandas as pd

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from witness_text import failing_question  # noqa: E402

ROOT = Path("runs/RQ1")
OUT = ROOT / "analysis"
SUTS = ["qwen", "internvl", "ministral"]
SUT_NAME = {"qwen": "Qwen3.5-4B", "internvl": "InternVL3.5-4B", "ministral": "Ministral-3-3B"}
TASKS = ["imagenet", "pope"]
TASK_NAME = {"imagenet": "ImageNet", "pope": "POPE"}


def _json(p: Path) -> dict:
    return json.loads(p.read_text()) if p.exists() else {}


def wilson(k: int, n: int, z: float = 1.96) -> tuple[float, float]:
    if n == 0:
        return np.nan, np.nan
    p, d = k / n, 1 + z * z / n
    c, h = (p + z * z / (2 * n)) / d, z * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return c - h, c + h


def levenshtein(a: str, b: str) -> int:
    prev = list(range(len(b) + 1))
    for i, ca in enumerate(a, 1):
        cur = [i]
        for j, cb in enumerate(b, 1):
            cur.append(min(prev[j] + 1, cur[j - 1] + 1, prev[j - 1] + (ca != cb)))
        prev = cur
    return prev[-1]


def chrf(text: str, ref: str) -> float:
    from sacrebleu.metrics import CHRF
    return CHRF(word_order=2).sentence_score(text, [ref]).score / 100


class ImageMetrics:
    def __init__(self):
        import torch
        import torchvision.transforms.functional as TF
        from torchmetrics.functional.image import multiscale_structural_similarity_index_measure as msssim
        self.torch, self.TF, self.msssim = torch, TF, msssim

    def load(self, p: Path, res: int | None = None):
        from PIL import Image
        img = Image.open(p).convert("RGB")
        if res is not None:  # the manipulator's preprocessing: shorter side to res (Lanczos), centre crop
            img = self.TF.resize(img, res, interpolation=self.TF.InterpolationMode.LANCZOS, antialias=True)
            img = self.TF.center_crop(img, [res, res])
        return self.TF.to_tensor(img).unsqueeze(0)

    def __call__(self, a, b) -> tuple[float, float]:
        ms = float(self.msssim(a, b, data_range=1.0))
        return ms, float(((a - b) ** 2).mean().sqrt())


def run_row(run: Path, im: ImageMetrics) -> dict:
    s, bp, fc = _json(run / "stats.json"), _json(run / "stage1_boundary_pair.json"), _json(run / "first_cross.json")
    meta = s.get("seed_metadata", {})
    found = bool(bp.get("failure") and bp.get("confirmed"))
    r = dict(task=meta.get("task"), sut=s["run_meta"].get("sut"), item=meta.get("item"), truth=s.get("truth"),
             g0=abs(s["anchor_g"]), found=found, runtime_s=s.get("runtime_seconds"),
             evals=(s.get("search_calls") or 0) + (s.get("extra_calls") or 0),
             first_failure_eval=fc.get("eval_idx") if found else np.nan, run=str(run))
    if not found:
        return r
    on, off = bp["on"], bp["off"]
    r.update(g_on=on["g"], g_off=off["g"])
    a_on, a_off, rec = im.load(run / "stage1_on.png"), im.load(run / "stage1_off.png"), im.load(run / "anchor_recon.png")
    orig = im.load(run / "origin.png", res=a_on.shape[-1])
    r["msssim_orig"], r["rmse_orig"] = im(a_on, orig)
    r["msssim_recon"], r["rmse_recon"] = im(a_on, rec)
    r["msssim_pair"], r["rmse_pair"] = im(a_on, a_off)
    q0 = bp.get("seed_question") or ""
    q_on = failing_question(run)               # as scored; the stored text is rendered again (witness_text.py)
    r["chrf_seed"], r["lev_seed"] = chrf(q_on, q0), levenshtein(q_on, q0)
    r["chrf_pair"], r["lev_pair"] = chrf(q_on, off["text"]), levenshtein(q_on, off["text"])
    x, lo, hi = np.asarray(on["genotype"], float), np.asarray(s["xl"], float), np.asarray(s["xu"], float)
    xmax = np.maximum(np.abs(lo), np.abs(hi))
    for name, (i, j) in (("img", s["image_slice"]), ("txt", s["text_slice"])):
        r[f"aggr_{name}"] = float(np.linalg.norm(x[i:j]) / np.linalg.norm(xmax[i:j]))
    return r


def collect() -> pd.DataFrame:
    """One row per finished run (stats.json present); cached, only new runs are measured."""
    OUT.mkdir(parents=True, exist_ok=True)
    cache = OUT / "runs.csv"
    old = pd.read_csv(cache) if cache.exists() else pd.DataFrame(columns=["run"])
    runs = sorted(str(Path(p).parent) for p in glob.glob(str(ROOT / "runs" / "*" / "*" / "*" / "stats.json")))
    todo = [r for r in runs if r not in set(old.run)]
    if todo:
        im = ImageMetrics()
        old = pd.concat([old, pd.DataFrame([run_row(Path(r), im) for r in todo])], ignore_index=True)
        old.to_csv(cache, index=False)
    return old[old.run.isin(runs)].reset_index(drop=True)


def _rows(df: pd.DataFrame):
    for t in TASKS:
        for s in SUTS:
            yield t, s, df[(df.task == t) & (df.sut == s)]


CLASSES = ("image", "text", "redundant", "joint")


def stage2_class(run: str):
    """Which applications of the failing corruption flip the answer on their own (stage 2):
    image part alone only (image), question part alone only (text), either alone (redundant),
    or only both together (joint)."""
    p = Path(run) / "stage2_isolation.json"
    if not p.exists():
        return None
    j = json.loads(p.read_text())
    i, x, b = j["fail_img"], j["fail_txt"], j["fail_both"]
    return "redundant" if i and x else "image" if i else "text" if x else "joint" if b else None


def boundary_table(df: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for t, s, g in _rows(df):
        f = g[g.found.astype(bool)]
        lo, hi = wilson(len(f), len(g))
        med = lambda c: f[c].median() if len(f) else np.nan
        cls = f.run.map(stage2_class)
        rows.append(dict(task=t, sut=s, runs=len(g), found=len(f), asr=len(f) / len(g) if len(g) else np.nan,
                         asr_lo=lo, asr_hi=hi, **{f"asr_{c}": (cls == c).sum() / len(g) if len(g) else np.nan for c in CLASSES}, **{c: med(c) for c in (
                             "msssim_orig", "rmse_orig", "msssim_recon", "rmse_recon", "chrf_seed", "lev_seed",
                             "msssim_pair", "rmse_pair", "chrf_pair", "lev_pair")},
                         g_on=f.g_on.abs().median() if len(f) else np.nan,
                         g_off=f.g_off.abs().median() if len(f) else np.nan))
    return pd.DataFrame(rows)


def efficiency_table(df: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for t, s, g in _rows(df):
        f = g[g.found.astype(bool)]
        s2calls = [_json(Path(r) / "stage2_isolation.json").get("calls") for r in f.run]
        rows.append(dict(task=t, sut=s, runs=len(g), runtime_s=g.runtime_s.median(), evals=g.evals.median(),
                         stage2_calls=np.nanmedian([c for c in s2calls if c is not None] or [np.nan]),
                         first_failure_eval=f.first_failure_eval.median(), aggr_img=f.aggr_img.mean(),
                         aggr_txt=f.aggr_txt.mean()))
    return pd.DataFrame(rows)


def _f(x, d=2):
    return "--" if pd.isna(x) else f"{x:.{d}f}"


def _head(t: str, i: int) -> str:
    return TASK_NAME[t] if i == 0 else ""


def boundary_tex(B: pd.DataFrame) -> str:
    shown = [c for c in CLASSES if B[f"asr_{c}"].fillna(0).gt(0).any()]      # drop classes that never occur
    k = len(shown)
    sh = lambda a, b: f"{a + k}-{b + k}"
    L = [r"\begin{tabular*}{\linewidth}{@{\extracolsep{\fill}}ll" + "r" * (1 + k) + r"rrrrrrrr@{}}", r"\toprule",
         r" & & \multicolumn{" + str(1 + k) + r"}{c}{Failure rate \%} & \multicolumn{4}{c}{Image to seed} & "
         r"\multicolumn{2}{c}{Question to seed} & \multicolumn{2}{c}{Equilibrium $|g|$}\\",
         r"\cmidrule(lr){3-" + str(3 + k) + "}" + rf"\cmidrule(lr){{{sh(4, 7)}}}\cmidrule(lr){{{sh(8, 9)}}}\cmidrule(l){{{sh(10, 11)}}}",
         r" & & & \multicolumn{" + str(k) + r"}{c}{decomposition} & \multicolumn{2}{c}{original} & "
         r"\multicolumn{2}{c}{codec recon.} & & & & \\",
         r"\cmidrule(lr){4-" + str(3 + k) + "}" + rf"\cmidrule(lr){{{sh(4, 5)}}}\cmidrule(lr){{{sh(6, 7)}}}",
         r"Task & Model & total [CI]$\uparrow$ & " + " & ".join(shown) + r" & MS-SSIM$\uparrow$ & RMSE$\downarrow$ & "
         r"MS-SSIM$\uparrow$ & RMSE$\downarrow$ & chrF++$\uparrow$ & Lev.$\downarrow$ & fail$\downarrow$ & hold$\downarrow$\\",
         r"\midrule"]
    for t in TASKS:
        for i, r in enumerate(B[B.task == t].itertuples()):
            asr = "--" if pd.isna(r.asr) else f"{100 * r.asr:.0f} [{100 * r.asr_lo:.0f}, {100 * r.asr_hi:.0f}]"
            dec = " & ".join(_f(100 * getattr(r, f"asr_{c}"), 0) for c in shown)
            L.append(f"{_head(t, i)} & {SUT_NAME[r.sut]} & {asr} & {dec} & {_f(r.msssim_orig)} & {_f(r.rmse_orig, 3)} & "
                     f"{_f(r.msssim_recon)} & {_f(r.rmse_recon, 3)} & {_f(r.chrf_seed)} & {_f(r.lev_seed, 0)} & "
                     f"{_f(r.g_on)} & {_f(r.g_off)}\\\\")
        if t != TASKS[-1]:
            L.append(r"\midrule")
    return "\n".join(L + [r"\bottomrule", r"\end{tabular*}"]) + "\n"

def efficiency_tex(E: pd.DataFrame) -> str:
    L = [r"\begin{tabular*}{\linewidth}{@{\extracolsep{\fill}}llrrrrrr@{}}", r"\toprule",
         r" & & Runtime & SUT eval. & Eval.\ to first & Stage-2 eval. & \multicolumn{2}{c}{Aggressiveness}\\",
         r"\cmidrule(l){7-8}",
         r"Task & Model & per run (s)$\downarrow$ & per run$\downarrow$ & failure$\downarrow$ & per failure$\downarrow$ & "
         r"image$\downarrow$ & question$\downarrow$\\", r"\midrule"]
    for t in TASKS:
        for i, r in enumerate(E[E.task == t].itertuples()):
            L.append(f"{_head(t, i)} & {SUT_NAME[r.sut]} & {_f(r.runtime_s, 0)} & {_f(r.evals, 0)} & "
                     f"{_f(r.first_failure_eval, 0)} & {_f(r.stage2_calls, 0)} & {_f(r.aggr_img)} & {_f(r.aggr_txt)}\\\\")
        if t != TASKS[-1]:
            L.append(r"\midrule")
    return "\n".join(L + [r"\bottomrule", r"\end{tabular*}"]) + "\n"


def margin_figure(df: pd.DataFrame):
    """Seed margin g0 of inputs with (found) and without (not found) a boundary pair, per model x task."""
    fig, axes = plt.subplots(1, 2, figsize=(7.0, 2.8), sharey=True)
    cols = {True: "0.35", False: "0.85"}
    for ax, t in zip(axes, TASKS):
        for i, s in enumerate(SUTS):
            g = df[(df.task == t) & (df.sut == s)]
            for k, fnd in enumerate((True, False)):
                v = g[g.found.astype(bool) == fnd].g0.dropna()
                if len(v):
                    ax.boxplot([v], positions=[i + (k - 0.5) * 0.36], widths=0.3, patch_artist=True, showfliers=False,
                               boxprops=dict(facecolor=cols[fnd], lw=0.7), medianprops=dict(color="black", lw=1.2),
                               whiskerprops=dict(lw=0.7), capprops=dict(lw=0.7))
        ax.set_xticks(range(len(SUTS)), [SUT_NAME[s] for s in SUTS], fontsize=7)
        ax.set_title(TASK_NAME[t], fontsize=9)
        ax.spines[["top", "right"]].set_visible(False)
    axes[0].set_ylabel(r"seed margin $g_0$ (nats)")
    h = [plt.Rectangle((0, 0), 1, 1, facecolor=cols[k], edgecolor="black", lw=0.7) for k in (True, False)]
    fig.legend(h, ["boundary pair found", "not found"], loc="upper center", ncol=2, fontsize=7, frameon=False,
               bbox_to_anchor=(0.5, 1.04))
    fig.tight_layout()
    return fig


def main(paper: Path) -> None:
    df = collect()
    B, E = boundary_table(df), efficiency_table(df)
    (paper / "tables").mkdir(parents=True, exist_ok=True)
    (paper / "tables" / "rq1_boundary.tex").write_text(boundary_tex(B))
    (paper / "tables" / "rq1_efficiency.tex").write_text(efficiency_tex(E))
    fig = margin_figure(df)
    fig.savefig(paper / "figures" / "rq1_margin.pdf", bbox_inches="tight")
    fig.savefig(OUT / "rq1_margin.png", dpi=130, bbox_inches="tight")
    B.to_csv(OUT / "boundary.csv", index=False)
    E.to_csv(OUT / "efficiency.csv", index=False)
    pd.set_option("display.width", 250)
    print(B.round(4).to_string(index=False))
    print(E.round(3).to_string(index=False))


if __name__ == "__main__":
    main(Path(sys.argv[1]) if len(sys.argv) > 1 else Path("../6af72b4ebb77bd75e414baf7"))
