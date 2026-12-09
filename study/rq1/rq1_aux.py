"""Analysis helpers for RQ1.ipynb (RQ1 isolation and RQ2 characterization of the RQ1.sh runs)."""
from __future__ import annotations

import json
import re
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from PIL import Image
from scipy import stats

HERE = Path(__file__).resolve().parent
SUTS = ["qwen", "internvl", "ministral"]
SUT_NAME = {"qwen": "Qwen3.5-4B", "internvl": "InternVL3.5-4B", "ministral": "Ministral-3-3B"}
TASKS = ["imagenet", "pope"]
TASK_NAME = {"imagenet": "ImageNet", "pope": "POPE"}
CLASSES = ["image", "text", "redundant", "joint"]
CLASS_NAME = {"image": "Image-driven", "text": "Text-driven", "redundant": "Redundant", "joint": "Joint"}
GREY = {"image": "0.25", "text": "0.55", "redundant": "0.75", "joint": "0.95"}


def _json(p: Path) -> dict:
    return json.loads(p.read_text()) if p.exists() else {}


def wilson(k: int, n: int, z: float = 1.96) -> tuple[float, float]:
    if n == 0:
        return (np.nan, np.nan)
    p = k / n
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return (c - h, c + h)


def _options(task: str) -> list[str]:
    return list(json.loads((HERE.parent / "seeds" / "geirhos16.json").read_text())) if task == "imagenet" else ["Yes", "No"]


def load(root: Path) -> pd.DataFrame:
    """summary.csv joined with the seed question, the flipped answer and the content-free prior's answer."""
    df = pd.read_csv(root / "summary.csv")
    seeds = pd.read_csv(HERE.parent / "seeds" / "inputs.csv")[["item", "prompt"]]
    df = df.merge(seeds, on="item", how="left")
    flip, prior = [], []
    for r in df.itertuples():
        run = Path(r.run)
        s, bp = _json(run / "stats.json"), _json(run / "stage1_boundary_pair.json")
        opts = _options(r.task)
        plp = s.get("prior_logprobs")
        prior.append(opts[int(np.argmax(plp))] if plp else None)
        ct = run / "canonical_trace.parquet"   # stage1_confirm: the boundary input re-scored alone
        t = pd.read_parquet(ct, columns=["stage", "argmax", "flipped"]) if ct.exists() else None
        t = t[(t.stage == "stage1_confirm") & t.flipped] if t is not None else None
        flip.append(opts[int(t.argmax.iloc[0])] if t is not None and len(t) else None)
    df["flip_answer"], df["prior_answer"] = flip, prior
    df["failed"] = df.stage1_confirmed.fillna(False).astype(bool)
    df["text_active"] = df.stage1_text_differs_on.astype("boolean") if "stage1_text_differs_on" in df else pd.NA
    df["prior_aligned"] = np.where(df.failed & df.flip_answer.notna(), df.flip_answer == df.prior_answer, np.nan)
    df["obj_kept"] = [_obj_kept(r) for r in df.itertuples()]
    return df


def _obj_kept(r) -> bool | None:
    """The key word of the seed question (POPE: the queried object; ImageNet: 'subject') still occurs as a whole word
    in the stage-1 question. The orthographic genes may edit protected words, so a typo in the object is possible."""
    q = r.stage1_question_on
    if not isinstance(q, str):
        return None
    m = re.match(r"Is there an? (.+) in the image\?", str(r.prompt)) if r.task == "pope" else None
    word = m.group(1) if m else ("subject" if r.task == "imagenet" else None)
    return None if word is None else re.search(rf"\b{re.escape(word)}\b", q, re.I) is not None


def strengths(df: pd.DataFrame, cache: Path, device: str = "cpu") -> pd.DataFrame:
    """LPIPS (image) and MiniLM sentence distance (question) of the stage-1 failure and of each stage-2 witness,
    against the codec reconstruction of the seed and the seed question. Cached per run."""
    from analysis.validity.proxies import ProxyModels
    old = pd.read_csv(cache) if cache.exists() else pd.DataFrame(columns=["run"])
    todo = df[df.failed & ~df.run.isin(old.run)]
    if len(todo):
        m = ProxyModels(device=device, local_files_only=True)
        rows = []
        for r in todo.itertuples():
            run = Path(r.run)
            ref = Image.open(run / "anchor_recon.png").convert("RGB")
            bp, iso = _json(run / "stage1_boundary_pair.json"), _json(run / "stage2_isolation.json")
            row = {"run": r.run}
            if (run / "stage1_on.png").exists():
                row["s1_lpips"] = m.lpips(ref, Image.open(run / "stage1_on.png").convert("RGB"))
            q = (bp.get("on") or {}).get("text")
            if q is not None:
                row["s1_dsem"] = 1 - m.minilm_cos(r.prompt, q)
            for b in iso.get("bisections", []):
                key = f"{b['part']}_{b['other']}"
                if b["part"] == "image":
                    p = run / f"stage2_{key}_on.png"
                    if p.exists():
                        row[f"w_lpips_{key}"] = m.lpips(ref, Image.open(p).convert("RGB"))
                else:
                    q = (b.get("on") or {}).get("text")
                    if q is not None:
                        row[f"w_dsem_{key}"] = 1 - m.minilm_cos(r.prompt, q)
            rows.append(row)
        old = pd.concat([old, pd.DataFrame(rows)], ignore_index=True)
        old.to_csv(cache, index=False)
    out = df.merge(old, on="run", how="left")
    # flip strength of each responsible modality at its minimal witness
    for part, col in (("image", "lpips"), ("text", "dsem")):
        z, f = f"w_{col}_{part}_zero", f"w_{col}_{part}_fixed"
        out[f"flip_{part}"] = out[z] if z in out else np.nan
        if f in out:
            out[f"flip_{part}"] = out[f"flip_{part}"].fillna(out[f])
    return out


# ---------------------------------------------------------------- RQ1

def rq1_table(df: pd.DataFrame) -> pd.DataFrame:
    """Per task x SUT: runs, failures (rate, Wilson 95% CI), class shares among failures, text-inert share."""
    rows = []
    for t in TASKS:
        for s in SUTS:
            g = df[(df.task == t) & (df.sut == s)]
            f = g[g.failed]
            lo, hi = wilson(len(f), len(g))
            row = dict(task=t, sut=s, runs=len(g), failures=len(f), rate=len(f) / max(len(g), 1), rate_lo=lo, rate_hi=hi,
                       text_inert=float((~f.text_active.astype(bool)).mean()) if len(f) else np.nan,
                       interaction_med=f.stage2_interaction.median())
            for c in CLASSES:
                row[c] = float((f.stage2_class == c).mean()) if len(f) else np.nan
            row["unconfirmed"] = float((f.stage2_class == "unconfirmed").mean()) if len(f) else np.nan
            rows.append(row)
    return pd.DataFrame(rows)


def rq1_figure(df: pd.DataFrame, note: str | None = None):
    """Class shares among failures per task x SUT; within each class, the part where the stage-1 question edit was
    inert (decoded question = seed question) is hatched."""
    fig, axes = plt.subplots(1, 2, figsize=(7.0, 2.6), sharey=True)
    for ax, t in zip(axes, TASKS):
        for i, s in enumerate(SUTS):
            f = df[(df.task == t) & (df.sut == s) & df.failed]
            n = len(f)
            bottom = 0.0
            for c in CLASSES:
                fc = f[f.stage2_class == c]
                act = float(fc.text_active.astype(bool).sum()) / n if n else 0
                ina = (len(fc) / n if n else 0) - act
                ax.bar(i, act, bottom=bottom, color=GREY[c], edgecolor="black", lw=0.5, width=0.7,
                       label=CLASS_NAME[c] if i == 0 and t == TASKS[0] else None)
                ax.bar(i, ina, bottom=bottom + act, color=GREY[c], edgecolor="black", lw=0.5, width=0.7, hatch="///")
                bottom += act + ina
            ax.text(i, 1.02, f"{n}/{len(df[(df.task == t) & (df.sut == s)])}" if len(df[(df.task == t) & (df.sut == s)]) else "pending", ha="center", va="bottom", fontsize=7)
        ax.set_xticks(range(len(SUTS)), [SUT_NAME[s] for s in SUTS], fontsize=7)
        ax.set_title(TASK_NAME[t], fontsize=9)
        ax.set_ylim(0, 1.12)
        ax.spines[["top", "right"]].set_visible(False)
    axes[0].set_ylabel("share of failures")
    h, l = axes[0].get_legend_handles_labels()
    h.append(plt.Rectangle((0, 0), 1, 1, facecolor="white", edgecolor="black", hatch="///", lw=0.5))
    l.append("question edit inert")
    fig.legend(h, l, loc="upper center", ncol=5, fontsize=7, frameon=False, bbox_to_anchor=(0.5, 1.08))
    if note:
        fig.suptitle(note, color="red", fontsize=8, y=1.16)
    fig.tight_layout()
    return fig


# ---------------------------------------------------------------- RQ2

def rq2_table(df: pd.DataFrame) -> pd.DataFrame:
    """Per class (pooled only in this overview; the paper keeps per task x SUT where shown): failures, median seed
    margin, image and question flip strength, share prior-aligned, median interaction."""
    f = df[df.failed & df.stage2_class.isin(CLASSES)]
    rows = []
    for t in TASKS:
        for c in CLASSES:
            g = f[(f.task == t) & (f.stage2_class == c)]
            rows.append(dict(task=t, cls=c, n=len(g), g0_med=g.g0.median(), flip_image_med=g.flip_image.median(),
                             flip_text_med=g.flip_text.median(), s1_lpips_med=g.s1_lpips.median() if "s1_lpips" in g else np.nan,
                             s1_dsem_med=g.s1_dsem.median() if "s1_dsem" in g else np.nan,
                             prior_aligned=g.prior_aligned.astype(float).mean(),
                             interaction_med=g.stage2_interaction.median()))
    return pd.DataFrame(rows)


def rq2_figure(df: pd.DataFrame, note: str | None = None):
    """Left: flip strength of the image (LPIPS) against the question (sentence distance) at the stage-1 boundary,
    marker per class. Right: seed margin g0 per class (one strip per task)."""
    f = df[df.failed & df.stage2_class.isin(CLASSES)]
    mk = {"image": "s", "text": "^", "redundant": "D", "joint": "o"}
    fig, (a, b) = plt.subplots(1, 2, figsize=(7.0, 2.6))
    for c in CLASSES:
        g = f[f.stage2_class == c]
        a.scatter(g.s1_lpips, g.s1_dsem, marker=mk[c], s=14, facecolor=GREY[c], edgecolor="black", lw=0.4,
                  label=f"{CLASS_NAME[c]} ({len(g)})")
    a.set_xlabel("image change at the boundary (LPIPS)")
    a.set_ylabel("question change (1 - MiniLM cos)")
    a.legend(fontsize=6, frameon=False)
    for j, t in enumerate(TASKS):
        for i, c in enumerate(CLASSES):
            v = f[(f.task == t) & (f.stage2_class == c)].g0.dropna()
            x = i + (j - 0.5) * 0.35
            b.scatter(np.full(len(v), x) + np.random.default_rng(0).uniform(-0.06, 0.06, len(v)), v, s=8,
                      marker="o" if t == "imagenet" else "x", color="black", lw=0.6,
                      label=TASK_NAME[t] if i == 0 else None)
            if len(v):
                b.hlines(v.median(), x - 0.12, x + 0.12, color="red", lw=1)
    b.set_xticks(range(len(CLASSES)), [CLASS_NAME[c] for c in CLASSES], fontsize=7)
    b.set_ylabel("seed margin $g_0$ (nats)")
    b.set_yscale("log")
    b.legend(fontsize=6, frameon=False)
    for ax in (a, b):
        ax.spines[["top", "right"]].set_visible(False)
    if note:
        fig.suptitle(note, color="red", fontsize=8)
    fig.tight_layout()
    return fig


def class_test(df: pd.DataFrame) -> pd.DataFrame:
    """Chi-squared test of independence of class and SUT, per task (pilot: descriptive only)."""
    rows = []
    for t in TASKS:
        f = df[(df.task == t) & df.failed & df.stage2_class.isin(CLASSES)]
        ct = pd.crosstab(f.sut, f.stage2_class)
        ct = ct.loc[:, ct.sum() > 0]
        if ct.shape[0] > 1 and ct.shape[1] > 1:
            chi2, p, dof, _ = stats.chi2_contingency(ct)
            rows.append(dict(task=t, chi2=chi2, dof=dof, p=p, n=int(ct.values.sum())))
    return pd.DataFrame(rows)


# ---------------------------------------------------------------- export

def _pct(x) -> str:
    return "--" if pd.isna(x) else f"{100 * x:.0f}"


def classes_tex(t1: pd.DataFrame) -> str:
    """generated/tables/failure_classes.tex: per task x SUT (no pooling)."""
    lines = [r"\begin{tabular}{@{}llrrrrrrr@{}}", r"\toprule",
             r"Task & SUT & Failures & Image-driven & Text-driven & Redundant & Joint & Question inert & Interaction\\",
             r"& & (of runs) & \% & \% & \% & \% & \% & median\\", r"\midrule"]
    for t in TASKS:
        for i, r in enumerate(t1[t1.task == t].itertuples()):
            lines.append(f"{TASK_NAME[t] if i == 0 else ''} & {SUT_NAME[r.sut]} & {f'{r.failures}/{r.runs}' if r.runs else 'pending'} & "
                         f"{_pct(r.image)} & {_pct(r.text)} & {_pct(r.redundant)} & {_pct(r.joint)} & "
                         f"{_pct(r.text_inert)} & {'--' if pd.isna(r.interaction_med) else f'{r.interaction_med:.2f}'}\\\\")
        if t != TASKS[-1]:
            lines.append(r"\midrule")
    lines += [r"\bottomrule", r"\end{tabular}"]
    return "\n".join(lines) + "\n"


def macros(df: pd.DataFrame, t1: pd.DataFrame, t2: pd.DataFrame, n_inputs: int) -> dict:
    f = df[df.failed]
    cls = f[f.stage2_class.isin(CLASSES)]
    mac = {"RQOneInputs": n_inputs, "RQOneRuns": len(df), "RQOneFailures": len(f),
           "RQOneFailRate": _pct(len(f) / max(len(df), 1)),
           "RQOneTextInert": _pct((~f.text_active.astype(bool)).mean() if len(f) else np.nan),
           "RQOneUnconfirmed": int((f.stage2_class == "unconfirmed").sum())}
    for c in CLASSES:
        mac[f"RQOneShare{c.capitalize()}"] = _pct((cls.stage2_class == c).mean() if len(cls) else np.nan)
    for t in TASKS:
        g = df[df.task == t]
        mac[f"RQOneFailRate{TASK_NAME[t]}"] = _pct(g.failed.mean())
    pa = cls.prior_aligned.astype(float)
    mac["RQTwoPriorAligned"] = _pct(pa.mean() if len(pa.dropna()) else np.nan)
    for c in CLASSES:
        g = cls[cls.stage2_class == c]
        mac[f"RQTwoGzero{c.capitalize()}"] = "--" if g.g0.dropna().empty else f"{g.g0.median():.2f}"
        mac[f"RQTwoPrior{c.capitalize()}"] = _pct(g.prior_aligned.astype(float).mean() if len(g) else np.nan)
        mac[f"RQTwoN{c.capitalize()}"] = len(g)
        for col, name in (("flip_image", "Lpips"), ("flip_text", "Dsem")):
            v = g[col].dropna() if col in g else pd.Series(dtype=float)
            mac[f"RQTwo{name}{c.capitalize()}"] = "--" if v.empty else f"{v.median():.3f}"
        v = g.stage2_interaction.dropna()
        mac[f"RQTwoInteraction{c.capitalize()}"] = "--" if v.empty else f"{v.median():.2f}"
    mac.update(cell_macros(df))
    act = cls[cls.text_active.fillna(False).astype(bool)]
    mac["RQOneTextActiveN"] = len(act)
    mac["RQOneJointOfActive"] = _pct((act.stage2_class == "joint").mean() if len(act) else np.nan)
    mac["RQOneJointInert"] = int(((cls.stage2_class == "joint") & ~cls.text_active.fillna(False).astype(bool)).sum())
    return mac


def _rng(vals: list[float], fmt) -> str:
    """'a' or 'a--b' over the SUTs with results (task-level summaries stay per model: a range, never a pooled value)."""
    v = [x for x in vals if not pd.isna(x)]
    if not v:
        return "--"
    lo, hi = fmt(min(v)), fmt(max(v))
    return lo if lo == hi else f"{lo}--{hi}"


def cell_macros(df: pd.DataFrame) -> dict:
    """Per task: ranges over the SUTs (each value computed per task x SUT), plus the number of finished SUTs."""
    pct, f2, f3 = _pct, (lambda x: f"{x:.2f}"), (lambda x: f"{x:.3f}")
    mac = {}
    for t in TASKS:
        T = TASK_NAME[t]
        cells = [(s, df[(df.task == t) & (df.sut == s)]) for s in SUTS]
        cells = [(s, g) for s, g in cells if len(g)]
        mac[f"RQOneSUTs{T}"] = len(cells)
        mac[f"RQOneRuns{T}"] = _rng([len(g) for _, g in cells], str)
        val = {}
        for s, g in cells:
            f = g[g.failed]
            c = f[f.stage2_class.isin(CLASSES)]
            act = c[c.text_active.fillna(False).astype(bool)]
            j, im = c[c.stage2_class == "joint"], c[c.stage2_class == "image"]
            tx = c[c.stage2_class == "text"]
            d = {"Rate": g.failed.mean(), "Image": (c.stage2_class == "image").mean(),
                 "Text": (c.stage2_class == "text").mean(), "Joint": (c.stage2_class == "joint").mean(),
                 "Redundant": (c.stage2_class == "redundant").mean(),
                 "Inert": (~f.text_active.fillna(False).astype(bool)).mean(),
                 "JointOfActive": (act.stage2_class == "joint").mean() if len(act) else np.nan,
                 "Prior": c.prior_aligned.astype(float).mean(),
                 "GzeroFail": f.g0.median(), "GzeroHold": g[~g.failed].g0.median(),
                 "InterJoint": j.stage2_interaction.median(),
                 "LpipsImage": im.flip_image.median() if "flip_image" in im else np.nan,
                 "LpipsJoint": j.flip_image.median() if "flip_image" in j else np.nan,
                 "DsemText": tx.flip_text.median() if "flip_text" in tx else np.nan,
                 "DsemJoint": j.flip_text.median() if "flip_text" in j else np.nan,
                 "ObjBrokenText": (tx.obj_kept == False).mean() if len(tx) else np.nan,   # noqa: E712
                 "ObjBrokenJoint": (j.obj_kept == False).mean() if len(j) else np.nan}   # noqa: E712
            if t == "pope":
                for lab in ("Yes", "No"):
                    d[f"Rate{lab}"] = g[g.truth == lab].failed.mean()
            for k, v in d.items():
                val.setdefault(k, []).append(v)
        for k, v in val.items():
            fmt = f3 if k.startswith(("Lpips", "Dsem")) else f2 if k.startswith(("Gzero", "Inter")) else pct
            mac[f"RQ{'Two' if k in RQ2_KEYS else 'One'}{k}{T}"] = _rng(v, fmt)
    return mac


RQ2_KEYS = {"Prior", "GzeroFail", "GzeroHold", "InterJoint", "LpipsImage", "LpipsJoint", "DsemText", "DsemJoint",
            "ObjBrokenText", "ObjBrokenJoint"}


def export(fig1, fig2, mac: dict, t1: pd.DataFrame, paper: Path) -> None:
    (paper / "figures").mkdir(parents=True, exist_ok=True)
    (paper / "generated" / "tables").mkdir(parents=True, exist_ok=True)
    for fig, name in ((fig1, "rq1"), (fig2, "rq2")):
        fig.suptitle("")
        fig.savefig(paper / "figures" / f"{name}.pdf", bbox_inches="tight")
    (paper / "generated" / "tables" / "failure_classes.tex").write_text(classes_tex(t1))
    (paper / "generated" / "rq1.tex").write_text("% Generated by mmb RQ1.ipynb; do not edit.\n" +
        "".join(f"\\newcommand{{\\{k}}}{{{v}}}\n" for k, v in mac.items()))
