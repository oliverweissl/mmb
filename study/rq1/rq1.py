"""RQ1-RQ3 runs: MMBA stage 1 (boundary testing) and stage 2 (isolation) for 3 SUTs x 2 tasks (driven by RQ1.sh).

One config per (SUT, task) holds every seed input of the task (identical inputs for every SUT), random seed 0,
30 generations x 50, canonical scoring with summed label log-probs, the RQ0 weights. ImageNet: the 16 Geirhos
categories as options (file order of study/seeds/geirhos16.json); POPE: Yes/No. Seed inputs: study/seeds/inputs.csv
(192 per task), or a subset (--items: item ids one per line or a CSV with an 'item' column; --n-*: first N per task).
The ORIGINAL image is exported from the parquet; the run's manipulator re-encodes it with the VQGAN codec.

  python study/rq1/rq1.py configs [--items FILE] [--n-imagenet N] [--n-pope N]   # writes ROOT/configs, ROOT/seeds
  python study/rq1/rq1.py summarise        # summary.csv, one row per run
"""
from __future__ import annotations

import argparse
import copy
import glob
import io
import json
import os
import re
import sys
from pathlib import Path

import pandas as pd
import yaml

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "analysis"))
from witness_text import witness_question  # noqa: E402

ROOT = Path(os.environ.get("RQ1_ROOT", "runs/RQ1"))
INPUTS = Path(__file__).resolve().parents[1] / "seeds" / "inputs.csv"
GEIRHOS = Path(__file__).resolve().parents[1] / "seeds" / "geirhos16.json"
IMAGENET = Path.home() / "data/imagenet-val-hf/data"
POPE = Path.home() / "data/pope/data"
SUTS = {"qwen": "Qwen/Qwen3.5-4B", "internvl": "OpenGVLab/InternVL3_5-4B-HF",
        "ministral": "mistralai/Ministral-3-3B-Instruct-2512"}
W_IMG, W_TXT = 2.875, 1.25   # RQ0 adopted pair (cellrand + snap image block)
PROMPT_IMAGENET = "What is the main subject in this image?"
BASE = {"device": "cuda", "cache_dirs": ["~/.cache/imagenet"], "generations": 30, "pop_size": 50, "seed": 0,
        "modality": "joint",
        "image": {"backend": "vqgan_latent", "preset": "f8-16384", "decode_batch_size": 1,
                  "latent": {"basis": "cellrand", "d": 16, "m_max": 0.2, "snap": True, "w_img": W_IMG}},
        "text": {"d": 16, "m_max": 1.0, "w_txt": W_TXT, "batch_size": 1,  # batched SONAR decoding is batch-dependent
                 "ortho": ["fragmentation", "character_noise", "saliency"]},  # MoST orthographic genes (2026-12-01)
        "optimizer": {"algorithm": "mmba", "proximity_only": True, "mmba": {"eps": 0.001, "tau": 0.0}}}


def options(task: str) -> list[str]:
    return list(json.loads(GEIRHOS.read_text())) if task == "imagenet" else ["Yes", "No"]


def select(n_imagenet: int | None = None, n_pope: int | None = None, items: Path | None = None) -> pd.DataFrame:
    """Seed inputs in run order: study/seeds/inputs.csv, optionally only the listed item ids or the first N per task."""
    df = pd.read_csv(INPUTS)
    if items is not None:
        txt = items.read_text()
        ids = list(pd.read_csv(items).item) if txt.startswith("item") else txt.split()
        return df.set_index("item").loc[ids].reset_index()
    n = {"imagenet": n_imagenet, "pope": n_pope}
    return pd.concat([g.head(n[t]) if n[t] is not None else g for t, g in df.groupby("task", sort=False)],
                     ignore_index=True)


def pilot_items(seed: int = 0) -> list[str]:
    """Pilot inputs drawn with random seed 0: ImageNet one per Geirhos category (file order), POPE 8 Yes + 8 No."""
    df = pd.read_csv(INPUTS)
    inet = df[df.task == "imagenet"].groupby("truth").sample(1, random_state=seed).set_index("truth").loc[options("imagenet")]
    pope = df[df.task == "pope"].groupby("truth").sample(8, random_state=seed).sort_values("truth", ascending=False)
    return list(inet.item) + list(pope.item)


def export_images(sel: pd.DataFrame) -> dict[str, str]:
    """Original (pre-codec) image of every selected item, as PNG under ROOT/seeds."""
    out_dir = ROOT / "seeds"
    out_dir.mkdir(parents=True, exist_ok=True)
    paths = {r.item: out_dir / (f"{r.item}.png" if r.task == "imagenet" else f"{r.image_source}.png")
             for r in sel.itertuples()}
    todo = sel[[not paths[i].exists() for i in sel.item]]
    from PIL import Image
    for f in sorted(glob.glob(str(IMAGENET / "*.parquet"))):
        part = todo[todo.item.str.startswith(f"imagenet_{Path(f).stem.split('-')[1]}_")]
        if len(part):
            imgs = pd.read_parquet(f, columns=["image"]).image
            for r in part.itertuples():
                Image.open(io.BytesIO(imgs.iloc[int(r.item.split("_")[-1])]["bytes"])).convert("RGB").save(paths[r.item])
    need = set(todo[todo.task == "pope"].image_source)
    for f in sorted(glob.glob(str(POPE / "test-*.parquet"))) if need else []:
        p = pd.read_parquet(f, columns=["image_source", "image"]).drop_duplicates("image_source")
        for r in p[p.image_source.isin(need)].itertuples():
            Image.open(io.BytesIO(r.image["bytes"])).convert("RGB").save(out_dir / f"{r.image_source}.png")
    return {k: str(v) for k, v in paths.items()}


def item_spec(r, image: str) -> dict:
    opts = options(r.task)
    if r.task == "imagenet":
        prompt, protect = PROMPT_IMAGENET, ["subject", "image"]
    else:
        prompt = r.prompt
        m = re.match(r"Is there an? (.+) in the image\?", prompt)
        protect = ([m.group(1)] if m else []) + ["image"]
    return {"image": image, "prompt": prompt, "template": "{slot}", "fillers": opts,
            # pair[1] is only a legacy slot (trace p_class_b); the margin is K-way over all options
            "pair": [r.truth, next(o for o in opts if o != r.truth)],
            "meta": {"task": r.task, "item": r.item, "truth": r.truth, "protect_words": protect}}


def write_configs(sel: pd.DataFrame, generations: int | None = None, pop_size: int | None = None,
                  force: bool = False) -> list[Path]:
    """One config per (SUT, task); an existing config is never changed silently (resume safety)."""
    images = export_images(sel)
    out = []
    for sut, model_id in SUTS.items():
        for task, g in sel.groupby("task", sort=False):
            c = copy.deepcopy(BASE)
            c.update(name=f"RQ1_{task}_{sut}", save_dir=str(ROOT / "runs" / task / sut), categories=options(task),
                     sut={"model_id": model_id, "batched_scoring": False, "label_logprob": "sum"},
                     seeds={"mode": "slot_items", "slot_items": {"items": [item_spec(r, images[r.item])
                                                                           for r in g.itertuples()]}},
                     tags={"exp_id": "RQ1", "task": task, "sut": sut})
            c["generations"] = generations or c["generations"]
            c["pop_size"] = pop_size or c["pop_size"]
            p = ROOT / "configs" / f"{sut}__{task}.yaml"
            p.parent.mkdir(parents=True, exist_ok=True)
            new = yaml.safe_dump(c, sort_keys=False, allow_unicode=True)
            if p.exists() and p.read_text() != new and not force:
                raise SystemExit(f"{p} exists with a different content (selection or budget changed); "
                                 "use a new RQ1_ROOT or --force")
            p.write_text(new)
            out.append(p)
    sel.to_csv(ROOT / "selection.csv", index=False)
    return out


def _json(p: Path) -> dict:
    return json.loads(p.read_text()) if p.exists() else {}


def _differs(q: str, q0: str) -> bool:
    """As mmb.pipeline.tester.question_differs (case and whitespace ignored)."""
    return " ".join(q.split()).casefold() != " ".join(q0.split()).casefold()


def summarise() -> pd.DataFrame:
    """summary.csv: one row per run (stage 1 and stage 2 side by side, analysed separately)."""
    rows = []
    for st in sorted(glob.glob(str(ROOT / "runs" / "*" / "*" / "*" / "stats.json"))):
        run = Path(st).parent
        s = json.loads(Path(st).read_text())
        meta = s.get("seed_metadata", {})
        fc, bp, iso = _json(run / "first_cross.json"), _json(run / "stage1_boundary_pair.json"), \
            _json(run / "stage2_isolation.json")
        on, off = bp.get("on", {}), bp.get("off", {})
        bis = {(b["part"], b["other"]): b for b in iso.get("bisections", [])}
        row = dict(task=meta.get("task"), sut=s["run_meta"].get("sut"), item=meta.get("item"), seed_idx=s["seed_idx"],
                   truth=s.get("truth"), anchor_argmax=s.get("anchor_argmax"), g0=s.get("anchor_g"),
                   prior_g=s.get("prior_g"), search_calls=s.get("search_calls"),
                   first_failure_eval=fc.get("eval_idx"),
                   stage1_failure=bp.get("failure", False), stage1_confirmed=bp.get("confirmed", False),
                   stage1_pair_source=bp.get("pair_source"), stage1_lam_on=bp.get("lam_on"),
                   stage1_lam_off=bp.get("lam_off"), stage1_gap=bp.get("gap"),
                   stage1_g_on=on.get("g"), stage1_g_off=off.get("g"), stage1_mag_on=on.get("magnitude"),
                   stage1_mag_image_on=on.get("mag_image"), stage1_mag_text_on=on.get("mag_text"),
                   stage1_text_differs_on=on.get("text_differs"), stage1_question_on=on.get("text"),
                   stage1_extra_calls=bp.get("nb_extra_calls"),
                   stage2_class=iso.get("class"), stage2_g_img=iso.get("g_img"), stage2_g_txt=iso.get("g_txt"),
                   stage2_g_both=iso.get("g_both"), stage2_interaction=iso.get("interaction"),
                   stage2_text_differs_txt=iso.get("text_differs_txt"), stage2_question_txt=iso.get("question_txt"),
                   stage2_text_differs_both=iso.get("text_differs_both"),
                   stage2_calls=iso.get("calls"), runtime_s=s.get("runtime_seconds"), run=str(run))
        for part in ("image", "text"):
            for other in ("zero", "fixed"):
                b = bis.get((part, other))
                if b is not None:
                    row.update({f"stage2_mu_{part}_{other}": b["mu_on"],
                                f"stage2_mag_{part}_{other}": b["on"].get(f"mag_{part}"),
                                f"stage2_confirmed_{part}_{other}": b["confirmed"],
                                f"stage2_text_differs_{part}_{other}": _differs(witness_question(run, part), iso["seed_question"])})
        rows.append(row)
    df = pd.DataFrame(rows)
    df.to_csv(ROOT / "summary.csv", index=False)
    return df


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    c = sub.add_parser("configs")
    c.add_argument("--items", type=Path)
    c.add_argument("--n-imagenet", type=int, help="first N ImageNet inputs only (default: all)")
    c.add_argument("--n-pope", type=int, help="first N POPE inputs only (default: all)")
    c.add_argument("--generations", type=int)
    c.add_argument("--pop-size", type=int)
    c.add_argument("--force", action="store_true")
    sub.add_parser("summarise")
    sub.add_parser("pilot").add_argument("out", type=Path)
    a = ap.parse_args()
    if a.cmd == "configs":
        sel = select(a.n_imagenet, a.n_pope, a.items)
        print("\n".join(map(str, write_configs(sel, a.generations, a.pop_size, a.force))))
    elif a.cmd == "pilot":
        a.out.write_text("\n".join(pilot_items()) + "\n")
    else:
        df = summarise()
        if len(df):
            print(df.groupby(["task", "sut"]).agg(runs=("item", "size"), failed=("stage1_confirmed", "sum")).to_string())
            print(df.groupby(["task", "sut", "stage2_class"]).size().to_string())


if __name__ == "__main__":
    main()
