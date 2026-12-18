"""Checks for the third review (CPU only; reads stored results, no model is run except tokenizers / image processors).

Q1 generation-confirmed failures: restrict to failures whose greedy generated answer is also wrong (generation.csv:
   map_fail != truth; strict variant: generated answer equals the scored wrong answer); class shares, stable5, act5.
Q2 label length: tokens per ImageNet category name per SUT tokenizer (encode(label, add_special_tokens=False), as
   mmb/sut/scorer.py scores a label), the wrong answers of the ImageNet failures, and whether single-token labels win.
Q3 stability as a rate: mean share of the five controls that repair a failure (boundary; deep where reached).
Q4 operators: failing / witness questions with a look-alike (homoglyph) or zero-width character vs only typos, splits
   and rewording; stable5 / valid per group.
Q5 counts: stage-2 unconfirmed failures and stage-1 pair reproduction, per setting; share of the stage-1 budget spent
   after the first failure.
Q6 one-pixel shift: the resolution of the stored inputs and what each SUT's image processor makes of it.

  PYTHONPATH=. python analysis/review3.py [q1 q2 ...]     # default: all; reads runs/RQ1/analysis/*.csv
"""
from __future__ import annotations

import glob
import json
import sys
import unicodedata
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image

sys.path.insert(0, "analysis")
sys.path.insert(0, "study/remedy")
from rq1 import OUT, ROOT, SUTS, TASKS, wilson  # noqa: E402
from rq2 import HOMO  # noqa: E402

CTRL3 = ("image_noise", "image_shift", "text_ctrl")
CTRL5 = CTRL3 + ("lower_first", "double_space")
MODEL = {"qwen": "Qwen/Qwen3.5-4B", "internvl": "OpenGVLab/InternVL3_5-4B-HF",
         "ministral": "mistralai/Ministral-3-3B-Instruct-2512"}
CATS = list(json.loads(Path("study/seeds/geirhos16.json").read_text()))
BUDGET = 1500
pd.set_option("display.width", 250); pd.set_option("display.max_columns", 40)


def b(s: pd.Series) -> pd.Series:
    return s.astype(str).str.lower().eq("true")


def pct(m) -> str:
    m = np.asarray(m, bool)
    if not len(m):
        return "--"
    lo, hi = wilson(int(m.sum()), len(m))
    return f"{100 * m.mean():.0f} [{100 * max(lo, 0):.0f},{100 * min(hi, 1):.0f}] n={len(m)}"


def table() -> pd.DataFrame:
    """One row per confirmed failure: triage (boundary + deep, five controls), oracles, generation, witness."""
    t = pd.read_csv(OUT / "triage_more.csv")
    g = pd.read_csv(OUT / "generation.csv")[["run", "truth", "map_fail", "score_fail", "agree_fail"]]
    f = pd.read_csv(OUT / "failures.csv")[["run", "wrong", "seed_question", "witness_question"]]
    o = pd.read_csv(OUT / "oracles.csv")[["run", "q_fail"]]
    df = t.merge(g, on="run", validate="1:1").merge(f, on="run", validate="1:1").merge(o, on="run", validate="1:1")
    df["reached"] = b(df.reached)
    for c in CTRL5:
        df[f"ok_fail_{c}"] = b(df[f"ok_fail_{c}"])
        df[f"ok_deep_{c}"] = b(df[f"ok_deep_{c}"]) & df.reached
    df["stable5"] = ~df[[f"ok_fail_{c}" for c in CTRL5]].any(axis=1)
    df["base"] = b(df.img_seed_top1)                       # RQ3 base: image oracle right on the seed
    df["valid"] = b(df.img_fail_top1) & b(df.qn_fail_ok)
    df["act5"] = df.valid & df.stable5
    df["gen_wrong"] = df.map_fail.astype(str) != df.truth.astype(str)
    df["gen_same"] = df.map_fail.astype(str) == df.score_fail.astype(str)
    return df


# ---------------------------------------------------------------- Q1
def q1(df: pd.DataFrame) -> None:
    print("\n=== Q1 generation-confirmed failures (gen = greedy generated answer mapped to a candidate)")
    runs = pd.read_csv(OUT / "runs.csv").groupby(["task", "sut"]).size()
    rows = []
    for (t, s), g in df.groupby(["task", "sut"]):
        for name, h in (("all", g), ("gen_wrong", g[g.gen_wrong]), ("gen_same", g[g.gen_same])):
            r = dict(task=t, sut=s, subset=name, n=len(h), fail_rate=round(100 * len(h) / runs[(t, s)]))
            for c in ("image", "text", "joint"):
                r[c] = round(100 * h.cls.eq(c).mean()) if len(h) else np.nan
            r["joint_largest"] = bool(len(h)) and h.cls.value_counts().idxmax() == "joint"
            hb = h[h.base]
            r["stable5"] = pct(hb.stable5)
            r["act5"] = pct(hb.act5)
            ht = hb[hb.cls == "text"]
            r["text_stable5"] = pct(ht.stable5) if len(ht) else "--"
            r["text_act5"] = pct(ht.act5) if len(ht) else "--"
            rows.append(r)
    print(pd.DataFrame(rows).to_string(index=False))
    print("generated answer not mappable to a candidate (% of failures):",
          df.groupby(["task", "sut"]).map_fail.apply(lambda x: round(100 * x.isna().mean(), 1)).to_dict())
    print("what InternVL / Ministral generate on ImageNet failures where gen == truth (top 5 by truth):")
    for s in ("internvl", "ministral"):
        h = df[(df.task == "imagenet") & (df.sut == s) & ~df.gen_wrong]
        print(" ", s, len(h), "scored wrong ->", h.score_fail.value_counts().head(5).to_dict())


# ---------------------------------------------------------------- Q2
def q2(df: pd.DataFrame) -> None:
    from transformers import AutoTokenizer
    print("\n=== Q2 ImageNet label length")
    ntok = {}
    for s, mid in MODEL.items():
        tok = AutoTokenizer.from_pretrained(mid, local_files_only=True)
        ntok[s] = {c: len(tok.encode(c, add_special_tokens=False)) for c in CATS}
    nt = pd.DataFrame(ntok)
    print("tokens per category (as scored):"); print(nt.T.to_string())
    im = df[df.task == "imagenet"]
    for s in SUTS:
        h = im[im.sut == s]
        n1 = {c for c in CATS if ntok[s][c] == 1}
        w = h.wrong.value_counts()
        print(f"\n{s}: {len(h)} failures; wrong answers {w.to_dict()}")
        print(f"  top-2 share {round(100 * w.head(2).sum() / len(h))}%, dog+bird {round(100 * w.reindex(['dog', 'bird']).fillna(0).sum() / len(h))}%;"
              f" single-token labels {len(n1)}/16 -> wrong answer single-token {pct(h.wrong.isin(n1))};"
              f" expected if uniform over the 15 other labels {round(100 * np.mean([len(n1 - {t}) / 15 for t in h.truth]))}%")
        longer = (h.wrong.map(ntok[s]) < h.truth.map(ntok[s])).mean(); shorter = (h.wrong.map(ntok[s]) > h.truth.map(ntok[s])).mean()
        print(f"  wrong label has fewer tokens than the truth {round(100 * longer)}%, more {round(100 * shorter)}%")
    # failure rate by number of tokens of the true label (all ImageNet runs)
    runs = pd.read_csv(OUT / "runs.csv")
    r = runs[runs.task == "imagenet"].copy()
    r["ntok"] = [ntok[s][t] for s, t in zip(r.sut, r.truth)]
    print("\nImageNet failure rate by tokens of the true label:"); print(r.groupby(["sut", "ntok"]).found.agg(["mean", "size"]).round(2).to_string())


# ---------------------------------------------------------------- Q3
def q3(df: pd.DataFrame) -> None:
    print("\n=== Q3 stability as a rate: mean share of the five controls that repair the failure (RQ3 base)")
    d = df[df.base].copy()
    d["rate"] = d[[f"ok_fail_{c}" for c in CTRL5]].mean(axis=1)
    d["rate_deep"] = d[[f"ok_deep_{c}" for c in CTRL5]].mean(axis=1).where(d.reached)
    out = d.groupby(["task", "sut", "cls"]).agg(n=("run", "size"), rate=("rate", "mean"), stable5=("stable5", "mean"),
                                                n_deep=("reached", "sum"), rate_deep=("rate_deep", "mean"))
    print((out.assign(rate=lambda x: (100 * x.rate).round(), stable5=lambda x: (100 * x.stable5).round(),
                      rate_deep=lambda x: (100 * x.rate_deep).round()).to_string()))
    print("per control, boundary, % repaired:")
    print(d.groupby(["task", "cls"])[[f"ok_fail_{c}" for c in CTRL5]].mean().mul(100).round().to_string())


# ---------------------------------------------------------------- Q4
def chars(q: str) -> tuple[bool, bool]:
    from remedy import CONFUSABLES
    q = str(q)
    zw = any(unicodedata.category(c) == "Cf" for c in q)
    homo = any(c in HOMO or c in CONFUSABLES for c in q)
    return zw, homo


def q4(df: pd.DataFrame) -> None:
    print("\n=== Q4 operators: look-alike / zero-width characters vs typos, splits, rewording only")
    d = df[df.cls.isin(["text", "joint"])].copy()
    for col, q in (("fail", "q_fail"), ("wit", "witness_question")):
        z = d[q].map(chars)
        d[f"zw_{col}"] = [a for a, _ in z]; d[f"homo_{col}"] = [h for _, h in z]
        d[f"real_{col}"] = ~(d[f"zw_{col}"] | d[f"homo_{col}"])
    print("share of questions (%):")
    print(d.groupby(["task", "cls"])[["real_fail", "zw_fail", "homo_fail", "real_wit", "zw_wit", "homo_wit"]].mean()
          .mul(100).round().to_string())
    print("\nRQ3 base, failing question realistic vs with zero-width/homoglyph: stable5, valid, act5 (pooled models)")
    h = d[d.base]
    rows = []
    for (t, c, r), g in h.groupby(["task", "cls", "real_fail"]):
        rows.append(dict(task=t, cls=c, realistic=r, n=len(g), stable5=pct(g.stable5), valid=pct(g.valid), act5=pct(g.act5)))
    print(pd.DataFrame(rows).to_string(index=False))
    print("\nper model, text-driven POPE:")
    rows = []
    for (s, r), g in h[(h.task == "pope") & (h.cls == "text")].groupby(["sut", "real_fail"]):
        rows.append(dict(sut=s, realistic=r, n=len(g), stable5=pct(g.stable5), valid=pct(g.valid), act5=pct(g.act5)))
    print(pd.DataFrame(rows).to_string(index=False))


# ---------------------------------------------------------------- Q5
def q5(_df: pd.DataFrame) -> None:
    print("\n=== Q5 counts")
    rows = []
    for p in sorted(glob.glob(str(ROOT / "runs" / "*" / "*" / "*" / "stats.json"))):
        s = json.loads(Path(p).read_text())
        s1, s2 = s.get("stage1") or {}, s.get("stage2") or {}
        rows.append(dict(task=s["seed_metadata"]["task"], sut=s["run_meta"]["sut"], found=bool(s1.get("failure")),
                         confirmed=s1.get("confirmed"), own=s1.get("own_bisection_confirmed"),
                         consistent=s1.get("canonical_consistent"), pair_source=s1.get("pair_source"),
                         cls=s2.get("class")))
    r = pd.DataFrame(rows)
    runs = pd.read_csv(OUT / "runs.csv")
    print(r.groupby(["task", "sut"]).agg(runs=("found", "size"), found=("found", "sum"),
                                         s1_confirmed=("confirmed", lambda x: int((x == True).sum())),  # noqa: E712
                                         s1_not_confirmed=("confirmed", lambda x: int((x == False).sum())),  # noqa: E712
                                         canonical_inconsistent=("consistent", lambda x: int((x == False).sum())),  # noqa: E712
                                         unconfirmed_s2=("cls", lambda x: int((x == "unconfirmed").sum())),
                                         no_class=("cls", lambda x: int(x.isna().sum()))).to_string())
    print("pair sources:", r[r.found].pair_source.value_counts().to_dict())
    f = runs[runs.found].copy()
    f["after"] = 1 - f.first_failure_eval / BUDGET
    print("share of the stage-1 budget (1,500 calls) spent after the first failure, median [IQR] %:")
    print(f.groupby(["task", "sut"]).after.describe()[["count", "25%", "50%", "75%"]].mul([1, 100, 100, 100]).round(1).to_string())
    print("all:", round(100 * f.after.median(), 1))


# ---------------------------------------------------------------- Q6
def q6(_df: pd.DataFrame) -> None:
    from transformers import AutoProcessor
    print("\n=== Q6 one-pixel shift")
    sizes = {Image.open(p).size for p in glob.glob(str(ROOT / "runs" / "*" / "*" / "*" / "stage1_on.png"))}
    print("stored failing images (where the shift is applied):", sizes)
    im = Image.new("RGB", sorted(sizes)[0], (128, 128, 128))
    for s, mid in MODEL.items():
        kw = {"max_pixels": 512 * 28 * 28} if s == "qwen" else {}     # as QwenVLScorer
        proc = AutoProcessor.from_pretrained(mid, local_files_only=True, **kw)
        x = proc.image_processor(images=[im], return_tensors="pt")
        info = {k: (tuple(v.shape) if hasattr(v, "shape") else v) for k, v in x.items()}
        if "image_grid_thw" in x:
            info["grid_thw"] = x["image_grid_thw"].tolist()
        if "image_sizes" in x:
            info["image_sizes"] = x["image_sizes"].tolist() if hasattr(x["image_sizes"], "tolist") else x["image_sizes"]
        print(s, type(proc.image_processor).__name__, info)


def main() -> None:
    from remedy import avoid_bad_cpus
    avoid_bad_cpus()
    which = sys.argv[1:] or ["q1", "q2", "q3", "q4", "q5", "q6"]
    df = table()
    for q in which:
        globals()[q](df)


if __name__ == "__main__":
    main()
