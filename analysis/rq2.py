"""RQ2: what characterizes the failures of each class (stage 2 of the RQ1.sh runs).

One row per confirmed failure (classes image / text / joint; redundant never occurs):
  - margin removed by each part alone: (g0 - g_part) / g0, 100% = the part alone flips the answer;
  - failing answer and the answer the model gives for a grey image with the seed question (content-free answer);
  - the question of the minimal text witness: are the task's key words still readable (look-alike characters mapped
    back), and which kinds of edit it contains (split word, look-alike characters, misspelling, reworded);
  - how close the minimal witnesses stay to the seed: image MS-SSIM to the codec reconstruction, question chrF++.

  PYTHONPATH=. python analysis/rq2.py [paper dir]   # per-failure cache runs/RQ1/analysis/failures.csv
"""
from __future__ import annotations

import difflib
import glob
import json
import sys
from pathlib import Path

import matplotlib
import texstyle  # noqa: F401
import numpy as np
import pandas as pd

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

from rq1 import ROOT, OUT, SUTS, SUT_NAME, TASKS, TASK_NAME, ImageMetrics, chrf, levenshtein, stage2_class  # noqa: E402

KINDS = ("split", "lookalike", "misspelled", "reworded")
KIND_NAME = {"split": "split word", "lookalike": "look-alike char.", "misspelled": "misspelling", "reworded": "reworded"}
CLS = ("image", "text", "joint")
CLS_NAME = {"image": "image-driven", "text": "text-driven", "joint": "joint"}
CLS_COLOR = {"image": "#1a5fb4", "text": "#e66100", "joint": "#813d9c"}
HOMO = {chr(c): l for c, l in ((0x430, "a"), (0x441, "c"), (0x435, "e"), (0x456, "i"), (0x458, "j"), (0x43e, "o"),
        (0x440, "p"), (0x455, "s"), (0x445, "x"), (0x443, "y"), (0x410, "A"), (0x412, "B"), (0x421, "C"), (0x415, "E"),
        (0x41d, "H"), (0x406, "I"), (0x41a, "K"), (0x41c, "M"), (0x41e, "O"), (0x420, "P"), (0x422, "T"), (0x425, "X"),
        (0x3a5, "Y"))}   # look-alike characters of the manipulator (mmb/manipulators/text.py) mapped back
ZW = "".join(map(chr, (0x200b, 0x200c, 0x200d)))


def readable(q: str) -> str:
    """The question as a reader sees it: look-alike characters mapped back, zero-width characters removed."""
    return "".join(HOMO.get(c, c) for c in q if c not in ZW)


def osa(a: str, b: str) -> int:
    """Edit distance with adjacent transpositions (a swapped letter pair is one typo)."""
    d = [[i + j if i * j == 0 else 0 for j in range(len(b) + 1)] for i in range(len(a) + 1)]
    for i in range(1, len(a) + 1):
        for j in range(1, len(b) + 1):
            d[i][j] = min(d[i - 1][j] + 1, d[i][j - 1] + 1, d[i - 1][j - 1] + (a[i - 1] != b[j - 1]))
            if i > 1 and j > 1 and a[i - 1] == b[j - 2] and a[i - 2] == b[j - 1]:
                d[i][j] = min(d[i][j], d[i - 2][j - 2] + 1)
    return d[-1][-1]


def edit_kinds(q: str, q0: str) -> dict:
    """Kinds of edit that turn the seed question q0 into q (word alignment of the readable question)."""
    k = dict.fromkeys(KINDS, False)
    k["lookalike"] = any(c in HOMO or c in ZW for c in q)
    a, b = q0.split(), readable(q).split()
    for op, i1, i2, j1, j2 in difflib.SequenceMatcher(a=a, b=b, autojunk=False).get_opcodes():
        if op == "equal":
            continue
        pairs = list(zip(a[i1:i2], b[j1:j2])) if (i2 - i1) == (j2 - j1) else [("".join(a[i1:i2]), "".join(b[j1:j2]))]
        if (j2 - j1) > (i2 - i1) and i2 > i1:
            k["split"] = True        # more words than in the seed: a word was split (possibly also misspelled)
        for w0, w1 in pairs:
            if w0 == w1:
                continue
            if w0 and w1 and len(w0) >= 3 and osa(w0.lower(), w1.lower()) <= max(1, round(len(w0) / 3)):
                k["misspelled"] = True
            else:
                k["reworded"] = True
    return k


def key_words_intact(q: str, words: list[str]) -> bool:
    r = " " + readable(q).lower() + " "
    return all(w.lower() in r for w in words)


def failure_row(run: Path, im: ImageMetrics) -> dict | None:
    cls = stage2_class(str(run))
    if cls not in CLS:
        return None
    s = json.loads((run / "stats.json").read_text())
    s2 = json.loads((run / "stage2_isolation.json").read_text())
    meta, cats = s["seed_metadata"], s["categories"]
    ct = pd.read_parquet(run / "canonical_trace.parquet")
    both = ct[ct.stage == "stage2_classify"].iloc[-1]
    g0 = s2["g0"]
    r = dict(task=meta["task"], sut=s["run_meta"]["sut"], item=meta["item"], truth=s["truth"], cls=cls, run=str(run),
             g0=g0, rm_img=(g0 - s2["g_img"]) / g0, rm_txt=(g0 - s2["g_txt"]) / g0,
             wrong=cats[int(both["argmax"])], grey=cats[int(np.argmax(s["prior_logprobs"]))],
             calls=s2.get("calls"), seed_question=s2["seed_question"])
    bis = {b["part"]: b for b in s2["bisections"]}
    rec = im.load(run / "anchor_recon.png")
    if "image" in bis:
        p = run / f"stage2_image_{'zero' if cls == 'image' else 'fixed'}_on.png"
        r["msssim"] = im(im.load(p), rec)[0] if p.exists() else np.nan
    if "text" in bis:
        q = bis["text"]["on"]["text"]
        r.update(witness_question=q, chrf=chrf(readable(q), s2["seed_question"]),
                 key_intact=key_words_intact(q, meta.get("protect_words", [])), **edit_kinds(q, s2["seed_question"]))
    return r


def collect() -> pd.DataFrame:
    OUT.mkdir(parents=True, exist_ok=True)
    cache = OUT / "failures.csv"
    runs = sorted(str(Path(p).parent) for p in glob.glob(str(ROOT / "runs" / "*" / "*" / "*" / "stage2_isolation.json")))
    old = pd.read_csv(cache) if cache.exists() else pd.DataFrame(columns=["run"])
    todo = [r for r in runs if r not in set(old.run)]
    if todo:
        im = ImageMetrics()
        new = [x for x in (failure_row(Path(r), im) for r in todo) if x is not None]
        old = pd.concat([old, pd.DataFrame(new)], ignore_index=True)
        old.to_csv(cache, index=False)
    return old[old.run.isin(runs)].reset_index(drop=True)


# ---------------------------------------------------------------- outputs

def _pct(x):
    return "--" if pd.isna(x) else f"{100 * x:.0f}"


def _f(x, d=2):
    return "--" if pd.isna(x) else f"{x:.{d}f}"


def _cells(df, t, s):
    return df[(df.task == t) & (df.sut == s)]


def witness_tex(df: pd.DataFrame) -> str:
    """Per model x task: where the wrong answer goes, and how close the minimal witnesses stay to the seed."""
    L = [r"\begin{tabular}{@{}ll" + "c" * 9 + r"@{}}", r"\toprule",
         r" & & \multicolumn{3}{c}{Wrong answer = grey-image answer (\%)} & \multicolumn{2}{c}{Image witness MS-SSIM$\uparrow$} & "
         r"\multicolumn{2}{c}{Question witness chrF++$\uparrow$} & \multicolumn{2}{c}{Key words intact (\%)$\uparrow$}\\",
         r"\cmidrule(lr){3-5}\cmidrule(lr){6-7}\cmidrule(lr){8-9}\cmidrule(l){10-11}",
         r"Task & Model & image & text & joint & image & joint & text & joint & text & joint\\", r"\midrule"]
    for t in TASKS:
        for i, s in enumerate(SUTS):
            g = _cells(df, t, s)
            by = {c: g[g.cls == c] for c in CLS}
            row = [_pct((by[c].wrong == by[c].grey).mean()) if len(by[c]) else "--" for c in CLS]
            row += [_f(by[c].msssim.median()) if len(by[c]) else "--" for c in ("image", "joint")]
            row += [_f(by[c].chrf.median()) if len(by[c]) else "--" for c in ("text", "joint")]
            row += [_pct(by[c].key_intact.astype(float).mean()) if len(by[c]) else "--" for c in ("text", "joint")]
            L.append(f"{TASK_NAME[t] if i == 0 else ''} & {SUT_NAME[s]} & " + " & ".join(row) + r"\\")
        if t != TASKS[-1]:
            L.append(r"\midrule")
    return "\n".join(L + [r"\bottomrule", r"\end{tabular}"]) + "\n"


def edits_tex(df: pd.DataFrame) -> str:
    """Per model x task: kinds of edit in the minimal question witness of text-driven and joint failures (% of failures)."""
    L = [r"\begin{tabular}{@{}ll" + "c" * 8 + r"@{}}", r"\toprule",
         r" & & \multicolumn{4}{c}{Text-driven failures (\%)} & \multicolumn{4}{c}{Joint failures (\%)}\\",
         r"\cmidrule(lr){3-6}\cmidrule(l){7-10}",
         r"Task & Model & " + " & ".join([KIND_NAME[k] for k in KINDS] * 2) + r"\\", r"\midrule"]
    for t in TASKS:
        for i, s in enumerate(SUTS):
            g = _cells(df, t, s)
            row = []
            for c in ("text", "joint"):
                h = g[g.cls == c]
                row += [_pct(h[k].astype(float).mean()) if len(h) else "--" for k in KINDS]
            L.append(f"{TASK_NAME[t] if i == 0 else ''} & {SUT_NAME[s]} & " + " & ".join(row) + r"\\")
        if t != TASKS[-1]:
            L.append(r"\midrule")
    return "\n".join(L + [r"\bottomrule", r"\end{tabular}"]) + "\n"


def parts_figure(df: pd.DataFrame):
    """Share of the seed margin each part removes alone; 100% = the part alone flips the answer."""
    lo, hi = -20, 160
    fig, axes = plt.subplots(2, 3, figsize=(7.0, 4.4), sharex=True, sharey=True)
    for r, t in enumerate(TASKS):
        for c, s in enumerate(SUTS):
            ax, g = axes[r, c], _cells(df, t, s)
            ax.axvspan(100, hi, color=CLS_COLOR["image"], alpha=0.07, lw=0)
            ax.axhspan(100, hi, color=CLS_COLOR["text"], alpha=0.07, lw=0)
            ax.axvline(100, color="0.4", lw=0.7, ls="--"); ax.axhline(100, color="0.4", lw=0.7, ls="--")
            for k in CLS:
                h = g[g.cls == k]
                ax.scatter(np.clip(100 * h.rm_img, lo, hi), np.clip(100 * h.rm_txt, lo, hi), s=9, lw=0, alpha=0.75,
                           color=CLS_COLOR[k], label=CLS_NAME[k])
            ax.set_xlim(lo, hi); ax.set_ylim(lo, hi)
            ax.set_xticks([0, 50, 100, 150]); ax.set_yticks([0, 50, 100, 150])
            ax.tick_params(labelsize=7)
            ax.spines[["top", "right"]].set_visible(False)
            if r == 0:
                ax.set_title(SUT_NAME[s], fontsize=9)
            if c == 0:
                ax.set_ylabel(r"\textbf{" + TASK_NAME[t] + "}\n" + r"question part alone (\%)", fontsize=8)
            if r == 1:
                ax.set_xlabel(r"image part alone (\%)", fontsize=8)
    axes[0, 0].text(155, 5, "image alone\nflips", fontsize=6.5, color=CLS_COLOR["image"], ha="right", va="bottom")
    axes[0, 0].text(-15, 155, "question alone flips", fontsize=6.5, color=CLS_COLOR["text"], ha="left", va="top")
    h, l = axes[0, 0].get_legend_handles_labels()
    fig.legend([plt.Line2D([], [], marker="o", ls="", color=CLS_COLOR[k], ms=5) for k in CLS], [CLS_NAME[k] for k in CLS],
               loc="upper center", ncol=3, fontsize=8, frameon=False, bbox_to_anchor=(0.5, 1.03))
    fig.tight_layout()
    return fig


def marked(q: str, q0: str) -> str:
    """The question as LaTeX with every edit underlined: words that differ from the seed, look-alike characters and
    zero-width characters (shown as a thin bar). matplotlib's usetex drops colours, so edits are marked by underlining."""
    from texstyle import tex_escape
    seed = q0.split()
    out = []
    words = q.split(" ")
    sm = difflib.SequenceMatcher(a=seed, b=[readable(w) for w in words], autojunk=False)
    same = {j for blk in sm.get_matching_blocks() for j in range(blk.b, blk.b + blk.size)}
    for j, w in enumerate(words):
        parts = []
        for ch in w:
            if ch in ZW:
                parts.append(r"\underline{\textbar}")
            elif ch in HOMO:
                parts.append(r"\underline{" + tex_escape(HOMO[ch]) + "}")
            else:
                parts.append(tex_escape(ch))
        s = "".join(parts)
        out.append(s if j in same else r"\underline{" + s + "}")
    return " ".join(out)


GALLERY = [  # (run, class): one failure per class, all InternVL3.5-4B, question key words intact
    ("runs/RQ1/runs/imagenet/internvl/RQ1_imagenet_internvl_seed_21_1796642980", "image"),
    ("runs/RQ1/runs/pope/internvl/RQ1_pope_internvl_seed_3_1796714857", "text"),
    ("runs/RQ1/runs/pope/internvl/RQ1_pope_internvl_seed_76_1796732394", "joint"),
]


def gallery_figure():
    import textwrap
    from PIL import Image
    cols = ["seed", "image part alone", "question part alone", "both parts"]
    fig, axes = plt.subplots(len(GALLERY), 4, figsize=(7.0, 1.95 * len(GALLERY)))
    for r, (run, cls) in enumerate(GALLERY):
        run = Path(run)
        s = json.loads((run / "stats.json").read_text()); s2 = json.loads((run / "stage2_isolation.json").read_text())
        cats = s["categories"]
        ct = pd.read_parquet(run / "canonical_trace.parquet")
        ans = [s["truth"]] + [cats[int(a)] for a in ct[ct.stage == "stage2_classify"]["argmax"]]
        q0 = s2["seed_question"]
        orig = Image.open(run / "origin.png").convert("RGB")
        on = Image.open(run / "stage1_on.png").convert("RGB")
        side = min(orig.size); orig = orig.crop(((orig.width - side) // 2, (orig.height - side) // 2,
                                                 (orig.width + side) // 2, (orig.height + side) // 2)).resize(on.size)
        imgs = [orig, on, orig, on]
        qs = [q0, q0, s2["question_txt"], s2["question_both"]]
        for c in range(4):
            ax = axes[r, c]
            ax.imshow(np.asarray(imgs[c])); ax.set_xticks([]); ax.set_yticks([])
            wrong = ans[c] != s["truth"]
            for sp in ax.spines.values():
                sp.set_color("#b3261e" if wrong else "0.6"); sp.set_linewidth(2.2 if wrong else 0.6)
            ax.set_xlabel(r"\parbox{1.6in}{\centering " + marked(qs[c], q0) + "}", fontsize=7, labelpad=2)
            ax.text(0.04, 0.95, r"\textbf{" + ans[c] + "}", transform=ax.transAxes, ha="left", va="top", fontsize=8.5,
                    color="white", bbox=dict(boxstyle="round,pad=0.25", lw=0, fc="#b3261e" if wrong else "#1a5fb4"))
            if r == 0:
                ax.set_title(r"\textbf{" + cols[c] + "}", fontsize=9, pad=4)
        axes[r, 0].set_ylabel(r"\textbf{" + CLS_NAME[cls] + r"}" + "\n" + TASK_NAME[s["seed_metadata"]["task"]],
                              fontsize=8.5, color=CLS_COLOR[cls])
    fig.tight_layout(h_pad=0.6, w_pad=0.4)
    return fig


def _badge(ax, x, y, a, wrong, transform, size=8):
    ax.text(x, y, r"\textbf{" + a + "}", transform=transform, ha="left", va="center", fontsize=size, color="white",
            bbox=dict(boxstyle="round,pad=0.22", lw=0, fc="#b3261e" if wrong else "#1a5fb4"))


def witness_pairs_figure():
    """Minimal witnesses next to their passing counterparts (the failures of the gallery): image pairs with their pixel
    difference, question pairs with the differing characters underlined."""
    from PIL import Image
    from matplotlib.gridspec import GridSpec
    fig = plt.figure(figsize=(7.0, 2.45))
    gs = GridSpec(2, 7, figure=fig, height_ratios=[1.0, 0.36], width_ratios=[1, 1, 1, 0.25, 1, 1, 1], hspace=0.38,
                  wspace=0.06, left=0.01, right=0.99, top=0.9, bottom=0.02)
    img_rows = [(GALLERY[0][0], "zero", 0, "image-driven (ImageNet)"),
                (GALLERY[2][0], "fixed", 2, "joint (POPE), question part held")]
    lefts = []
    for k, (run, other, row, label) in enumerate(img_rows):
        run = Path(run)
        s = json.loads((run / "stats.json").read_text())
        ct = pd.read_parquet(run / "canonical_trace.parquet")
        wrong_ans = s["categories"][int(ct[ct.stage == "stage2_classify"].iloc[row]["argmax"])]
        off = np.asarray(Image.open(run / f"stage2_image_{other}_off.png").convert("RGB"))
        on = np.asarray(Image.open(run / f"stage2_image_{other}_on.png").convert("RGB"))
        d = np.abs(on.astype(float) - off.astype(float)).max(2)
        cells = [(off, "passes", s["truth"], False), (on, "fails", wrong_ans, True), (None, "difference", None, None)]
        for j, (im, title, a, wrong) in enumerate(cells):
            ax = fig.add_subplot(gs[0, 4 * k + j]); ax.set_xticks([]); ax.set_yticks([])
            if im is None:
                from scipy.ndimage import binary_dilation
                ax.imshow(on.mean(2), cmap="Greys_r", vmin=-400, vmax=300)                     # faded grey copy of the image
                ch = binary_dilation(d > 8, iterations=2)                                     # changed pixels, widened to be visible
                ax.imshow(np.dstack([np.full(d.shape, 0.70), np.full(d.shape, 0.15), np.full(d.shape, 0.12), ch * 1.0]))
                ax.set_xlabel(f"{100 * (d > 8).mean():.1f}" + r"\% of the pixels change", fontsize=7, labelpad=2)
                for sp in ax.spines.values(): sp.set_color("0.6"); sp.set_linewidth(0.6)
            else:
                ax.imshow(im)
                for sp in ax.spines.values():
                    sp.set_color("#b3261e" if wrong else "0.6"); sp.set_linewidth(2.0 if wrong else 0.6)
                _badge(ax, 0.05, 0.9, a, wrong, ax.transAxes)
            ax.set_title(title, fontsize=8, pad=2)
            if j == 0:
                x_left, y_top = ax.get_position().x0, ax.get_position().y1
        lefts.append(x_left)
        fig.text(x_left, y_top + 0.075, r"\textbf{Image witness}: " + label, ha="left", va="bottom", fontsize=8.5)
    axq = fig.add_subplot(gs[1, :]); axq.axis("off")
    for k, (run, label) in enumerate([(GALLERY[1][0], "text-driven (POPE)"), (GALLERY[2][0], "joint (POPE), image part held")]):
        s = json.loads((Path(run) / "stats.json").read_text())
        s2 = json.loads((Path(run) / "stage2_isolation.json").read_text())
        b = next(x for x in s2["bisections"] if x["part"] == "text")
        other = next(c for c in s["categories"] if c != s["truth"])
        x0 = (lefts[k] - axq.get_position().x0) / axq.get_position().width
        axq.text(x0, 1.0, r"\textbf{Question witness}: " + label, fontsize=8.5, va="top", transform=axq.transAxes)
        for i, (q, a, wrong) in enumerate(((b["off"]["text"], s["truth"], False), (b["on"]["text"], other, True))):
            y = 0.52 - 0.4 * i
            _badge(axq, x0, y, a, wrong, axq.transAxes)
            axq.text(x0 + 0.05, y, ("passes: " if not wrong else "fails: ") + marked(q, b["off"]["text"]),
                     fontsize=8, va="center", transform=axq.transAxes)
    return fig


def main(paper: Path) -> None:
    df = collect()
    (paper / "generated" / "tables").mkdir(parents=True, exist_ok=True)
    (paper / "generated" / "tables" / "rq2_witness.tex").write_text(witness_tex(df))
    (paper / "generated" / "tables" / "rq2_edits.tex").write_text(edits_tex(df))
    (paper / "generated" / "figures").mkdir(parents=True, exist_ok=True)
    for name, fig, sub in (("rq2_parts", parts_figure(df), "figures"), ("gallery", gallery_figure(), "generated/figures"),
                           ("rq2_witness_pairs", witness_pairs_figure(), "figures")):
        fig.savefig(paper / sub / f"{name}.pdf", bbox_inches="tight")
        fig.savefig(OUT / f"{name}.png", dpi=130, bbox_inches="tight")
    print(witness_tex(df)); print(edits_tex(df))


if __name__ == "__main__":
    main(Path(sys.argv[1]) if len(sys.argv) > 1 else Path("../6af72b4ebb77bd75e414baf7"))
