"""Triage of the deep (strengthened) failures and two extra meaning-free question controls (reviewer M2: is the
flakiness of the failures an artefact of stopping at the boundary, and are the controls too few?).

Inputs: the confirmed RQ1 failures (transfer.failures(), 741) and study/deep (runs/RQ1/analysis/deep.csv: per failure,
the first common scale k_deep in {1, 1.1, 1.25, 1.5, 2} x lambda* with g <= -1, 241 reached).

GPU part, one sut__task per process, resumable per run (shard runs/RQ1/analysis/triage_more/<sut>__<task>.csv):
  (i)  deep failures: re-render the deep input (scale(on, k_deep), the run's own manipulator, as study/deep), save it as
       triage_more/inputs/<sut>__<task>/<run>.png with its question, and re-score it (g_render_deep must equal g_deep of
       deep.csv, the question must equal q_deep);
  (ii) two extra meaning-free question controls, on the boundary failing input (stage1_on.png + its question; base
       score g_base must equal remedy.csv g_fail_none), on the deep input, and on the seed (anchor_recon.png + seed
       question: the control must keep it correct):
         lower_first   the first letter of the question lowercased ("Is there ..." -> "is there ...")
         double_space  the first space between words doubled ("Is there" -> "Is  there")
       ok_* = the answer is the truth again (repaired); changed_* = the control changed the question at all.
  Every input is scored on the source model, one input at a time (deep._score_rendered = the canonical path), with
  Ministral scored at the date of its run.

Oracle wrapper: adds img_deep (absolute path of the saved deep image) and q_deep to runs/RQ1/analysis/oracles.csv and
applies the paper's validity oracles (analysis/oracles.py) to these columns only:
  image  ImageNet ConvNeXt-Base (GPU), POPE OWLv2 with the seed-calibrated threshold (GPU)
  question  normalised question rules + NLI (CPU)
Summary: valid_deep = img_deep_top1 & qn_deep_ok (over failures whose seed the image oracle judges correctly, as in the
paper), stable3_deep = no paper control repairs it (deep.csv), stable5_deep = and neither extra control repairs it,
actionable_deep = valid_deep & stable_deep; boundary-level stable5 / actionable5 next to the paper's 3-control numbers.

  PYTHONPATH=. python study/triage_more/triage_more.py --only qwen__pope [--limit N]   # GPU
  PYTHONPATH=. python study/triage_more/triage_more.py --oracles image|pope|question   # after all shards (GPU|GPU|CPU)
  PYTHONPATH=. python study/triage_more/triage_more.py --summary                       # CPU
  PYTHONPATH=. python study/triage_more/triage_more.py --check                         # CPU: inputs and controls
"""
from __future__ import annotations

import argparse
import gc
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image

sys.path.insert(0, ".")
sys.path.insert(0, "analysis")
sys.path.insert(0, "study/deep")
sys.path.insert(0, "study/remedy")
sys.path.insert(0, "study/transfer")
sys.path.insert(0, "study/sensitivity")
from remedy import avoid_bad_cpus  # noqa: E402

ROOT = Path("runs/RQ1")
OUT = ROOT / "analysis"
SHARDS = OUT / "triage_more"
INPUTS = SHARDS / "inputs"
DEEP = OUT / "deep.csv"
REMEDY = OUT / "remedy.csv"
ORACLES = OUT / "oracles.csv"
CSV = OUT / "triage_more.csv"
PAPER_CTRL = ("image_noise", "image_shift", "text_ctrl")


def lower_first(q: str) -> str:
    """Control: lowercase the first letter of the question (a no-op if it is already lowercase)."""
    i = next((k for k, c in enumerate(q) if c.isalpha()), None)
    return q if i is None else q[:i] + q[i].lower() + q[i + 1:]


def double_space(q: str) -> str:
    """Control: double the first space between two words."""
    i = next((k for k in range(1, len(q) - 1) if q[k] == " " and q[k - 1] != " " and q[k + 1] != " "), None)
    return q if i is None else q[:i] + "  " + q[i + 1:]


CONTROLS = {"lower_first": lower_first, "double_space": double_space}


def _b(s: pd.Series) -> pd.Series:
    return s.astype(str).str.lower().eq("true")


def deep_table() -> pd.DataFrame:
    d = pd.read_csv(DEEP)
    d["reached"] = _b(d.reached)
    return d


def _controls(score, im, q: str, truth: int, prefix: str) -> dict:
    r = {}
    for name, fq in CONTROLS.items():
        q2 = fq(q)
        g, a = score(im, q2)
        r.update({f"g_{prefix}_{name}": g, f"ok_{prefix}_{name}": a == truth, f"changed_{prefix}_{name}": q2 != q})
    return r


def triage_row(tester, f: dict, d: pd.Series, bp: dict, s2: dict, img_dir: Path) -> dict:
    from deep import _score_rendered
    rp = Path(f["run"])
    score = lambda im, q: _score_rendered(tester, im, q)
    truth = tester._truth_idx
    r = dict(run=f["run"], sut=f["source"], task=f["task"], cls=f["cls"], reached=bool(d.reached))
    # boundary failing input, as stored (the input the paper's controls were applied to)
    im, q = Image.open(rp / "stage1_on.png").convert("RGB"), bp["on"]["text"]
    r["g_base"], _ = score(im, q)
    r.update(_controls(score, im, q, truth, "fail"))
    # seed: the controls must keep it correct
    im0, q0 = Image.open(rp / "anchor_recon.png").convert("RGB"), s2["seed_question"]
    r["g_seed"], _ = score(im0, q0)
    r.update(_controls(score, im0, q0, truth, "seed"))
    if not d.reached:
        return r
    sp = tester._optimizer.space
    G = sp.scale(np.asarray(bp["on"]["genotype"], float), float(d.k_deep))
    ims, txs = tester._manipulator.manipulate(candidates=None, weights=G[None])
    imd, qd = ims[0].convert("RGB"), txs[0]
    img_dir.mkdir(parents=True, exist_ok=True)
    path = img_dir / f"{rp.name}.png"
    imd.save(path)
    r.update(img_deep=str(path.resolve()), q_deep_render=qd, q_deep_match=qd == d.q_deep)
    r["g_render_deep"], _ = score(imd, qd)
    r.update(_controls(score, imd, qd, truth, "deep"))
    return r


def run(only: str, limit: int | None) -> None:
    import torch
    from deep import setup, run_seed, _save
    from sensitivity import prepare
    from transfer import failures
    sut, task = only.split("__")
    shard = SHARDS / f"{only}.csv"
    rows = pd.read_csv(shard).to_dict("records") if shard.exists() else []
    seen = {r["run"] for r in rows}
    deep = deep_table().set_index("run")
    todo = [f for f in failures() if f["source"] == sut and f["task"] == task and f["run"] not in seen]
    missing = [f["run"] for f in todo if f["run"] not in deep.index]
    if missing:
        raise SystemExit(f"{len(missing)} failures without a deep.csv row (run study/deep first), e.g. {missing[0]}")
    if limit:
        todo = todo[:limit]
    if not todo:
        print(only, "complete", len(rows)); return
    comp, seeds, tester = setup(only)
    for i, f in enumerate(todo):
        rp = Path(f["run"])
        bp = json.loads((rp / "stage1_boundary_pair.json").read_text())
        s2 = json.loads((rp / "stage2_isolation.json").read_text())
        seed = run_seed(comp, seeds, rp)
        with torch.no_grad():
            prepare(tester, seed)
            r = triage_row(tester, f, deep.loc[f["run"]], bp, s2, INPUTS / only)
        rows.append(r)
        _save(rows, shard)
        print(only, i + 1, len(todo), r["cls"], "reached", r["reached"],
              {k: r[k] for k in r if k.startswith("ok_")}, flush=True)
    del tester, comp, seeds; gc.collect(); torch.cuda.empty_cache()
    print("done", only, len(rows))


def merged() -> pd.DataFrame:
    parts = sorted(SHARDS.glob("*.csv"))
    if not parts:
        raise SystemExit(f"no shards in {SHARDS}")
    return pd.concat([pd.read_csv(p) for p in parts], ignore_index=True)


def oracles(which: str) -> None:
    """Apply the paper's validity oracles to the deep inputs (new columns img_deep_*, qn_deep_* of oracles.csv)."""
    import oracles as O
    t = merged()
    o = pd.read_csv(ORACLES)
    deep = t[_b(t.reached)].set_index("run")
    o["img_deep"] = o.run.map(deep.img_deep)
    o["q_deep"] = o.run.map(deep.q_deep_render)
    for c in ("top1", "top5", "p"):                # pre-create: oracles.py assigns several new columns per row
        if f"img_deep_{c}" not in o:
            o[f"img_deep_{c}"] = np.nan
    O.save(o)
    {"image": lambda: O.image(cols=("deep",)), "pope": lambda: O.pope(cols=("deep",)),
     "question": lambda: O.question_norm(cols=("deep",))}[which]()


def summary() -> None:
    from rq1 import wilson
    t = merged()
    d = deep_table()[["run", "k_deep", "g_deep", "q_deep"] + [f"ok_deep_{c}" for c in PAPER_CTRL]]
    rem = pd.read_csv(REMEDY)[["run", "g_fail_none"] + [f"ok_fail_{c}" for c in PAPER_CTRL]]
    o = pd.read_csv(ORACLES)
    df = t.merge(d, on="run", how="left", validate="1:1").merge(rem, on="run", how="left", validate="1:1")
    keep = ["run", "img_seed_top1", "img_fail_top1", "qn_fail_ok"] + [c for c in ("img_deep_top1", "qn_deep_ok") if c in o]
    df = df.merge(o[keep], on="run", how="left", validate="1:1")
    df["reached"] = _b(df.reached)
    # checks: the control path reproduces the stored scores
    chk = dict(n=len(df), base_vs_remedy=int((df.g_base - df.g_fail_none).abs().gt(1e-3).sum()),
               deep_render_vs_deep=int((df.g_render_deep - df.g_deep).abs().gt(1e-3)[df.reached].sum()),
               deep_question_mismatch=int((~_b(df.q_deep_match))[df.reached].sum()))
    print("reproduction mismatches:", chk)
    for p in ("fail", "seed", "deep"):
        for c in CONTROLS:
            if f"ok_{p}_{c}" in df:
                df[f"ok_{p}_{c}"] = _b(df[f"ok_{p}_{c}"])
    for c in PAPER_CTRL:
        df[f"ok_fail_{c}"] = _b(df[f"ok_fail_{c}"]); df[f"ok_deep_{c}"] = _b(df[f"ok_deep_{c}"])
    df["stable3"] = ~df[[f"ok_fail_{c}" for c in PAPER_CTRL]].any(axis=1)
    df["stable5"] = df.stable3 & ~df[[f"ok_fail_{c}" for c in CONTROLS]].any(axis=1)
    df["stable3_deep"] = df.reached & ~df[[f"ok_deep_{c}" for c in PAPER_CTRL]].any(axis=1)
    df["stable5_deep"] = df.stable3_deep & ~df[[f"ok_deep_{c}" for c in CONTROLS]].any(axis=1)
    df["valid"] = _b(df.img_fail_top1) & _b(df.qn_fail_ok)
    has_v = "img_deep_top1" in df and "qn_deep_ok" in df
    df["valid_deep"] = (df.reached & _b(df.img_deep_top1) & _b(df.qn_deep_ok)) if has_v else False
    df.to_csv(CSV, index=False)
    ok = df[_b(df.img_seed_top1)]               # as the paper: oracle right on the seed

    def pct(m):
        m = np.asarray(m, bool)
        if not len(m):
            return "--"
        lo, hi = wilson(int(m.sum()), len(m))
        return f"{100 * m.mean():.0f} [{100 * max(lo, 0):.0f},{100 * min(hi, 1):.0f}]"

    groups = list(ok.groupby(["task", "sut", "cls"])) + [((tk, "all", c), g) for (tk, c), g in ok.groupby(["task", "cls"])]
    rows = []
    for (task, sut, cls), g in groups:
        r = dict(task=task, sut=sut, cls=cls, n=len(g), reach=pct(g.reached),
                 stable3=pct(g.stable3), stable5=pct(g.stable5),
                 act3=pct(g.valid & g.stable3), act5=pct(g.valid & g.stable5))
        for c in CONTROLS:
            r[f"rep_{c}"] = pct(g[f"ok_fail_{c}"])
        h = g[g.reached]
        r.update(stable3_deep=pct(h.stable3_deep), stable5_deep=pct(h.stable5_deep))
        if has_v:
            r.update(valid_deep=pct(h.valid_deep), act3_deep=pct(h.valid_deep & h.stable3_deep),
                     act5_deep=pct(h.valid_deep & h.stable5_deep),
                     act5_deep_of_all=pct(g.valid_deep & g.stable5_deep))
        rows.append(r)
    pd.set_option("display.width", 300); pd.set_option("display.max_columns", 40)
    print("shares in % [Wilson 95%] over failures whose seed the image oracle judges correctly; *_deep over the failures"
          " that reach g <= -1, act5_deep_of_all over all failures; rep_* = repaired by the extra control at the boundary")
    print(pd.DataFrame(rows).to_string(index=False))
    print("\nseed retention under the extra controls (%):")
    print(df.groupby("task")[[f"ok_seed_{c}" for c in CONTROLS]].mean().mul(100).round(1).to_string())
    print("\ncontrol changed the question (%, boundary / deep):")
    print(df.groupby("task")[[f"changed_{p}_{c}" for p in ("fail", "deep") for c in CONTROLS
                              if f"changed_{p}_{c}" in df]].agg(lambda x: round(100 * _b(x.dropna()).mean(), 1)).to_string())


def check() -> None:
    """CPU: inputs exist and agree, and the controls do what they say."""
    zw = chr(0x200B)                               # zero-width space before the first letter
    for q, lf, ds in (("Is there a dining table in the image?", "is there a dining table in the image?",
                       "Is  there a dining table in the image?"),
                      (zw + "Is there a car?", zw + "is there a car?", zw + "Is  there a car?"),
                      ("is there a car?", "is there a car?", "is  there a car?"),
                      ("What is the main subject in this image?", "what is the main subject in this image?",
                       "What  is the main subject in this image?")):
        assert lower_first(q) == lf, (q, lower_first(q))
        assert double_space(q) == ds, (q, double_space(q))
    from transfer import failures
    F = failures()
    d = deep_table().set_index("run")
    rem = pd.read_csv(REMEDY).set_index("run")
    o = pd.read_csv(ORACLES).set_index("run")
    miss = {k: sum(f["run"] not in t.index for f in F) for k, t in (("deep", d), ("remedy", rem), ("oracles", o))}
    files = sum(not all((Path(f["run"]) / x).exists() for x in ("stage1_on.png", "anchor_recon.png",
                                                               "stage1_boundary_pair.json", "stage2_isolation.json"))
                for f in F)
    q_same = sum(json.loads((Path(f["run"]) / "stage1_boundary_pair.json").read_text())["on"]["text"] == rem.at[f["run"], "q_fail"]
                 for f in F)
    ch = {c: sum(fq(f["q"]) != f["q"] for f in F) for c, fq in CONTROLS.items()}
    cfgs = sorted(p.stem for p in (ROOT / "configs").glob("*.yaml"))
    print(dict(failures=len(F), missing_rows=miss, runs_missing_files=files, boundary_question_eq_remedy=f"{q_same}/{len(F)}",
               deep_reached=int(d.reached.sum()), control_changes_boundary_question=ch, configs=cfgs,
               shards_done={p.stem: len(pd.read_csv(p)) for p in sorted(SHARDS.glob("*.csv"))}))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--only", help="sut__task, e.g. qwen__pope (GPU, one per process)")
    ap.add_argument("--limit", type=int, default=None)
    ap.add_argument("--oracles", choices=("image", "pope", "question"))
    ap.add_argument("--summary", action="store_true")
    ap.add_argument("--check", action="store_true")
    a = ap.parse_args()
    avoid_bad_cpus()
    if a.check:
        check()
    elif a.summary:
        summary()
    elif a.oracles:
        oracles(a.oracles)
    elif a.only:
        run(a.only, a.limit)
    else:
        raise SystemExit("give --only sut__task, --oracles, --summary or --check")


if __name__ == "__main__":
    main()
