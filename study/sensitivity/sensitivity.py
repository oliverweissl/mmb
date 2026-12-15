"""Sensitivity of the stage-2 failure classes (reviewer checks: are joint failures an artefact of bisecting to the
boundary, or of the calibration weights?). For every stage-2 failure of RQ1, re-renders inputs from the stored
genotypes with the run's own manipulator and scores them canonically (one input at a time, as in the study).

The stage-1 boundary lambda* lies at a median 0.96-0.99 of the search failure, so the bisection hardly weakens the
failure x. Both manipulators are linear in weight x gene (image latent offset w_img * m_max * c, text embedding
offset w_txt * m_max * c, orthographic severity min(1, w_txt * ortho_max * |c|)), so scaling one block of x by k is
exactly the input that weight k * w would give. Per failure:

  k_img in {0.87, 1.13, 1.5, 2}   (0.87 / 1.13: one calibration step, w_img 2.5 / 3.25 instead of 2.875)
  k_txt in {0.8, 1.2, 1.5, 2}     (0.8 / 1.2: one calibration step, w_txt 1.0 / 1.5 instead of 1.25)

the image part alone and the text part alone scaled by k (does a part that fails only jointly fail on its own when
moderately stronger?), and x with one block scaled (does the failure survive the other weighting, and with which
class?).

  PYTHONPATH=. python study/sensitivity/sensitivity.py [--limit N] [--only sut__task]
  -> runs/RQ1/analysis/sensitivity.csv (resumable per run)
"""
from __future__ import annotations

import argparse
import datetime
import gc
import glob
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import yaml

sys.path.insert(0, ".")
from run import load_config, _disable_hub_kernels, _build_tester  # noqa: E402
from mmb.core import CriterionCollection  # noqa: E402
from mmb.objectives.criteria import build_criteria  # noqa: E402
from mmb.pipeline.bootstrap import init_shared_components, prepare_pipeline_seeds  # noqa: E402
from mmb.pipeline.config import apply_modality, resolve_categories  # noqa: E402
from mmb.pipeline.imagenet import ImageNetCache  # noqa: E402
from mmb.pipeline.isolation import classify  # noqa: E402
from mmb.pipeline.seed_context import seed_target_class  # noqa: E402
from mmb.pipeline.tester import effective_candidates, effective_prompt_template  # noqa: E402

ROOT = Path("runs/RQ1")
CSV = ROOT / "analysis" / "sensitivity.csv"
K_IMG = (2.5 / 2.875, 3.25 / 2.875, 1.5, 2.0)
K_TXT = (1.0 / 1.25, 1.5 / 1.25, 1.5, 2.0)


def prepare(tester, seed) -> None:
    """The per-seed set-up of VLMBoundaryTester._run_seed (manipulator, space, truth, suffix), without the search."""
    cands = effective_candidates(seed)
    cats = cands if cands is not None else (seed.class_a, seed.class_b)
    tester._seed_question = effective_prompt_template(seed, tester._config)
    tester._truth_idx = cats.index(seed.class_a)
    tester._extra_rows = []
    tester._answer_suffix = tester._config.answer_format.format(categories=", ".join(cats))
    tester._current_categories = tuple(cats)
    protect = (seed.metadata or {}).get("protect_words") or None
    tester._manipulator.prepare(seed.image, tester._seed_question,
                                exclude_words=frozenset(w.lower() for w in protect) if protect else None,
                                target_class=seed_target_class(seed), origin_class=seed.class_a)
    tester._optimizer.set_space(tester._manipulator)


def fails(g: float) -> bool:
    return g < 0.0


def classify_at(tester, sp, G):
    gi, gt, gb = tester._canonical_g(np.stack([sp.scale_block(G, 0.0, "text"), sp.scale_block(G, 0.0, "image"), G]),
                                     "sens")
    return classify(fails(gi), fails(gt)), float(gi), float(gt), float(gb)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--limit", type=int, default=None)
    ap.add_argument("--only", default=None)
    ap.add_argument("--csv", default=str(CSV))
    a = ap.parse_args()
    csv = Path(a.csv)
    done = pd.read_csv(csv) if csv.exists() else pd.DataFrame(columns=["run"])
    seen = set(done.run)
    for cfg_path in sorted((ROOT / "configs").glob("*.yaml")):
        sut, task = cfg_path.stem.split("__")
        if a.only and cfg_path.stem != a.only:
            continue
        runs = []
        for p in sorted(glob.glob(str(ROOT / "runs" / task / sut / "*" / "stage2_isolation.json"))):
            iso = json.loads(Path(p).read_text())
            if iso["class"] in ("image", "text", "joint", "redundant") and str(Path(p).parent) not in seen:
                runs.append(Path(p).parent)
        if a.limit:
            runs = runs[:a.limit]
        if not runs:
            continue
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
        for i, run in enumerate(runs):
            s = json.loads((run / "stats.json").read_text())
            iso = json.loads((run / "stage2_isolation.json").read_text())
            bp = json.loads((run / "stage1_boundary_pair.json").read_text())
            idx = int(run.name.split("_seed_")[1].split("_")[0])
            seed = seeds[idx]
            assert seed.metadata["item"] == s["seed_metadata"]["item"], (run, seed.metadata["item"])
            if sut == "ministral":
                ts = int(run.name.rsplit("_", 1)[1])
                comp.sut.scorer.date = datetime.datetime.fromtimestamp(ts).strftime("%Y-%m-%d")
            with torch.no_grad():
                prepare(tester, seed)
                sp = tester._optimizer.space
                on = np.asarray(bp["on"]["genotype"], float)
                lam = float(bp["lam_on"])
                C = on / lam
                r = dict(run=str(run), sut=sut, task=task, cls=iso["class"], lam_star=lam)
                c, gi, gt, gb = classify_at(tester, sp, on)          # reproduction check of stage 2
                r.update(repro=(c == iso["class"]), g_both_repro=gb, g_both_stored=iso["g_both"])
                x_img, x_txt = sp.scale_block(on, 0.0, "text"), sp.scale_block(on, 0.0, "image")
                for part, ks, alone in (("image", K_IMG, x_img), ("text", K_TXT, x_txt)):
                    G = [sp.scale_block(alone, k, part) for k in ks] + [sp.scale_block(on, k, part) for k in ks]
                    g = tester._canonical_g(np.stack(G), "sens")
                    for j, k in enumerate(ks):
                        r[f"g_{part}_alone_x{k:g}"] = float(g[j])
                        r[f"g_both_{part}_x{k:g}"] = float(g[len(ks) + j])
                        if part == "image":
                            r[f"g_img_at_wimg_x{k:g}"] = float(g[j])
                        else:
                            r[f"g_txt_at_wtxt_x{k:g}"] = float(g[j])
            done = pd.concat([done, pd.DataFrame([r])], ignore_index=True)
            done.to_csv(csv, index=False)
            print(cfg_path.stem, i + 1, len(runs), r["cls"], r["repro"], flush=True)
        del tester, comp, seeds; gc.collect(); torch.cuda.empty_cache()
    print("done", len(done))


if __name__ == "__main__":
    main()
