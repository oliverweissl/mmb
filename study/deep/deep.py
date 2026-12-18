"""Deep failures (reviewer W2/Q2: is the flakiness of the RQ1 failures an artefact of stopping the search at a near-tie?).
For every confirmed stage-2 failure of RQ1 (image / text / joint, as in transfer.failures(): 741), start from the stage-1
failing genotype x = on (common scale lambda* of the search failure) and push the COMMON strength further, k in
{1, 1.1, 1.25, 1.5, 2} (scale(x, k), i.e. lambda = k * lambda*), re-rendered with the run's own manipulator and scored
canonically (one input at a time, as in the study). The deep failure is the first k with g <= -1 nat (k = 1 when x
itself is already that deep; none if not reached by k = 2). Both manipulators are linear in their genes (image
latent offset, text embedding offset, orthographic severity min(1, ...)), so k > 1 is the same corruption, stronger;
genes may leave [-1, 1], as in study/sensitivity.

At the deep failure:
  (a) class with the stage-2 part-alone logic (mmb.pipeline.isolation.classify): image part alone (text block 0) and
      text part alone (image block 0) at that scale, fails = g < 0;
  (b) the three meaningless controls of study/remedy (Gaussian pixel noise sigma 2/255 with rng(0), 1-px roll, space
      before '?') applied to the rendered image / question and re-scored on the same model; ok = answer is the truth
      again (repaired); stable_deep = no control repairs it.
Also scored: the rendered deep input without a control (g_render; must equal g_deep), as a check that the control path
reproduces the canonical path.

  PYTHONPATH=. python study/deep/deep.py --only qwen__imagenet [--limit N]   # GPU, one sut__task per process;
        -> runs/RQ1/analysis/deep/<sut>__<task>.csv (resumable per run; one shard per process, no shared-file races)
  PYTHONPATH=. python study/deep/deep.py --summary
        -> merges the shards into runs/RQ1/analysis/deep.csv and prints, per model x task x original class: share
           reaching g <= -1, class at the deep point vs original, stable share at the deep point vs the original
           stable share (remedy.csv controls, as analysis/actionable.py)
"""
from __future__ import annotations

import argparse
import datetime
import gc
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, ".")
sys.path.insert(0, "analysis")
sys.path.insert(0, "study/transfer")
sys.path.insert(0, "study/remedy")
sys.path.insert(0, "study/sensitivity")
from remedy import avoid_bad_cpus, image_noise, image_shift, text_ctrl  # noqa: E402
from transfer import failures  # noqa: E402

ROOT = Path("runs/RQ1")
SHARDS = ROOT / "analysis" / "deep"
CSV = ROOT / "analysis" / "deep.csv"
REMEDY = ROOT / "analysis" / "remedy.csv"
KS = (1.0, 1.1, 1.25, 1.5, 2.0)
DEEP_G = -1.0
CONTROLS = {"image_noise": (image_noise, None), "image_shift": (image_shift, None), "text_ctrl": (None, text_ctrl)}
CLS_ORDER = ["image", "text", "joint", "redundant", "none"]


def _save(rows: list[dict], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp")
    pd.DataFrame(rows).to_csv(tmp, index=False)
    tmp.replace(path)


def _score_rendered(tester, im, q: str) -> tuple[float, int]:
    """Score one rendered input exactly like VLMBoundaryTester._canonical (process_input under the device lock)."""
    import torch
    from mmb import distlock
    from mmb.objectives.targeted_balance import kway_margin
    with torch.no_grad(), distlock.lock(tester._sut.device_str):
        lp = tester._sut.process_input(im, text=q + tester._answer_suffix, categories=tuple(tester._current_categories))
    lp = lp.float().cpu().numpy().ravel()
    return float(kway_margin(lp, tester._truth_idx)), int(lp.argmax())


def deep_row(tester, f: dict, bp: dict) -> dict:
    from mmb.pipeline.isolation import classify
    sp = tester._optimizer.space
    on = np.asarray(bp["on"]["genotype"], float)
    lam = float(bp["lam_on"])
    r = dict(run=f["run"], sut=f["source"], task=f["task"], cls=f["cls"], truth=f["truth"], lam_star=lam,
             g_star_stored=float(bp["on"]["g"]))
    G_deep, k_deep = None, None
    for k in KS:                                   # first scale with g <= -1 (stop early: at most 5 calls)
        G = sp.scale(on, k)
        g = float(tester._canonical_g(G[None], "deep")[0])
        r[f"g_x{k:g}"] = g
        if g <= DEEP_G:
            G_deep, k_deep = G, k
            break
    if G_deep is None:
        r.update(reached=False, k_deep=np.nan, lambda_deep=np.nan, g_deep=np.nan, cls_deep="none")
        return r
    r.update(reached=True, k_deep=k_deep, lambda_deep=k_deep * lam, g_deep=r[f"g_x{k_deep:g}"])
    gi, gt = tester._canonical_g(np.stack([sp.scale_block(G_deep, 0.0, "text"),     # image part alone
                                           sp.scale_block(G_deep, 0.0, "image")]),  # text part alone
                                 "deep_parts")
    r.update(g_img_alone_deep=float(gi), g_txt_alone_deep=float(gt), cls_deep=classify(gi < 0.0, gt < 0.0))
    ims, txs = tester._manipulator.manipulate(candidates=None, weights=G_deep[None])
    im, q = ims[0].convert("RGB"), txs[0]
    r["q_deep"] = q
    r["g_render"], _ = _score_rendered(tester, im, q)
    truth = tester._truth_idx
    any_ok = False
    for name, (fi, fq) in CONTROLS.items():
        g, a = _score_rendered(tester, fi(im) if fi else im, fq(q) if fq else q)
        r[f"g_deep_{name}"], r[f"ok_deep_{name}"] = g, a == truth
        any_ok |= a == truth
    r["stable_deep"] = not any_ok
    return r


def run(only: str, limit: int | None) -> None:
    import torch
    from sensitivity import prepare

    sut, task = only.split("__")
    shard = SHARDS / f"{only}.csv"
    rows = pd.read_csv(shard).to_dict("records") if shard.exists() else []
    seen = {r["run"] for r in rows}
    todo = [f for f in failures() if f["source"] == sut and f["task"] == task and f["run"] not in seen]
    if limit:
        todo = todo[:limit]
    if not todo:
        print(only, "complete", len(rows)); return
    comp, seeds, tester = setup(only)
    for i, f in enumerate(todo):
        rp = Path(f["run"])
        bp = json.loads((rp / "stage1_boundary_pair.json").read_text())
        seed = run_seed(comp, seeds, rp)
        with torch.no_grad():
            prepare(tester, seed)
            r = deep_row(tester, f, bp)
        rows.append(r)
        _save(rows, shard)
        print(only, i + 1, len(todo), r["cls"], "k_deep", r["k_deep"], r["cls_deep"], "stable", r.get("stable_deep"),
              flush=True)
    del tester, comp, seeds; gc.collect(); torch.cuda.empty_cache()
    print("done", only, len(rows))


def setup(only: str):
    """Model, manipulators, seeds and tester of one sut__task, built from the run config as in the study."""
    import yaml
    from run import load_config, _disable_hub_kernels, _build_tester
    from mmb.core import CriterionCollection
    from mmb.objectives.criteria import build_criteria
    from mmb.pipeline.bootstrap import init_shared_components, prepare_pipeline_seeds
    from mmb.pipeline.config import apply_modality, resolve_categories
    from mmb.pipeline.imagenet import ImageNetCache
    cfg_path = ROOT / "configs" / f"{only}.yaml"
    if not cfg_path.exists():
        raise SystemExit(f"no config {cfg_path}")
    exp = apply_modality(load_config(yaml.safe_load(cfg_path.read_text())))
    if "ministral" not in exp.sut.model_id.lower():
        _disable_hub_kernels()
    data = ImageNetCache(dirs=exp.cache_dirs)
    exp = resolve_categories(exp, data.labels())
    comp = init_shared_components(exp, data)
    seeds = prepare_pipeline_seeds(comp, exp)
    tester = _build_tester(exp, comp.sut, comp.image_manip, comp.text_manip,
                           CriterionCollection(*[c() for c in build_criteria(
                               exp.modality, exp.optimizer.boundary_objective, exp.optimizer.proximity_only)]))
    return comp, seeds, tester


def run_seed(comp, seeds, rp: Path):
    """The seed of run rp (checked against its stats.json); for Ministral, set the scorer to the run's date (its chat
    template writes the date into the system prompt)."""
    s = json.loads((rp / "stats.json").read_text())
    seed = seeds[int(rp.name.split("_seed_")[1].split("_")[0])]
    assert seed.metadata["item"] == s["seed_metadata"]["item"], (rp, seed.metadata["item"])
    if s["run_meta"]["sut"] == "ministral":
        ts = int(rp.name.rsplit("_", 1)[1])
        comp.sut.scorer.date = datetime.datetime.fromtimestamp(ts).strftime("%Y-%m-%d")
    return seed


def _b(s: pd.Series) -> pd.Series:
    return s.astype(str).str.lower().eq("true")


def summary() -> None:
    parts = sorted(SHARDS.glob("*.csv"))
    if not parts:
        raise SystemExit(f"no shards in {SHARDS}")
    df = pd.concat([pd.read_csv(p) for p in parts], ignore_index=True)
    rem = pd.read_csv(REMEDY)
    ctrl = ["ok_fail_image_noise", "ok_fail_image_shift", "ok_fail_text_ctrl"]
    rem["stable_orig"] = ~(_b(rem[ctrl[0]]) | _b(rem[ctrl[1]]) | _b(rem[ctrl[2]]))
    for c in ["k_deep", "g_deep", "g_render", "cls_deep", "stable_deep"] + [f"ok_deep_{c}" for c in CONTROLS]:
        if c not in df:                            # no failure of any shard reached g <= -1
            df[c] = np.nan
    df = df.merge(rem[["run", "stable_orig"]], on="run", how="left", validate="1:1")
    df.to_csv(CSV, index=False)
    df["reached"] = _b(df.reached)
    df["stable_deep"] = _b(df.stable_deep) & df.reached
    bad = df[df.reached & (df.g_render - df.g_deep).abs().gt(1e-3)]
    print(f"{len(df)} failures from {len(parts)} shards -> {CSV};",
          f"render/canonical mismatch (|g_render - g_deep| > 1e-3): {len(bad)}")
    pct = lambda x: round(100 * float(np.mean(x)), 1) if len(x) else np.nan
    rows = []
    for (t, s, c), g in df.groupby(["task", "sut", "cls"]):
        d = g[g.reached]
        r = dict(task=t, sut=s, cls=c, n=len(g), reach=pct(g.reached), k_deep_med=d.k_deep.median(),
                 stable_orig=pct(g.stable_orig), stable_orig_reached=pct(d.stable_orig), stable_deep=pct(d.stable_deep))
        for k in CLS_ORDER[:-1]:
            r[f"deep_{k}"] = pct(d.cls_deep.eq(k))
        rows.append(r)
    pd.set_option("display.width", 250); pd.set_option("display.max_columns", 30)
    print("\nper task x model x original class (deep_* and stable_* in % of the failures that reach g <= -1;"
          " stable_orig over all n)")
    print(pd.DataFrame(rows).to_string(index=False))
    print("\noriginal class (rows) x class at the deep point (cols), counts, per task")
    for t, g in df.groupby("task"):
        print(t); print(pd.crosstab(g.cls, g.cls_deep).reindex(columns=[c for c in CLS_ORDER if c in set(g.cls_deep)]))
    print("\nstability at the deep point vs original, per task x class (pooled over models, reached only)")
    d = df[df.reached]
    print(d.groupby(["task", "cls"]).agg(n=("run", "size"), stable_orig=("stable_orig", pct),
                                          stable_deep=("stable_deep", pct)).to_string())
    print("\nrepaired by each control at the deep point (%, reached only)")
    print(d.groupby(["task", "cls"])[[f"ok_deep_{c}" for c in CONTROLS]].agg(lambda x: pct(_b(x))).to_string())


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--only", help="sut__task, e.g. qwen__imagenet (one per process)")
    ap.add_argument("--limit", type=int, default=None)
    ap.add_argument("--summary", action="store_true")
    a = ap.parse_args()
    avoid_bad_cpus()
    if a.summary:
        summary()
    elif a.only:
        run(a.only, a.limit)
    else:
        raise SystemExit("give --only sut__task (GPU) or --summary")


if __name__ == "__main__":
    main()
