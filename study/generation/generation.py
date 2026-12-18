"""Greedy-generation agreement: for every confirmed RQ1 failure, does the answer the source model GENERATES (greedy,
do_sample=False, max_new_tokens=10) match the answer it SCORES (argmax of the summed label log-probs)?

Per failure, on its source model only, for the failing input (stage1_on.png + failing question + answer suffix) and the
seed (anchor_recon.png + seed question + suffix): the prompt goes through the scorer's own chat-template path
(scorer._prepare_inputs, including the Ministral date pin via scorer.date as in study/transfer/transfer.py), then
  gen_<input>     generated text (special tokens dropped, stripped);
  map_<input>     the option it names: lowercase, punctuation stripped, the option whose words occur first in the
                  text (multi-word options as a word sequence); "other" if none occurs;
  score_<input>   scored answer (score_categories_sum_tensor, re-scored in the same process), g_<input> its margin;
  agree_<input>   map == score; also stored_<input>: the answer stored in transfer.csv for the source model.

  PYTHONPATH=. python study/generation/generation.py --source qwen   # GPU, one source per process (resumable)
  PYTHONPATH=. python study/generation/generation.py --summary       # agreement % per task x source x class
  PYTHONPATH=. python study/generation/generation.py --check         # CPU: the option mapping on examples
"""
from __future__ import annotations

import gc
import os
import re
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image

sys.path.insert(0, "analysis")
sys.path.insert(0, "study/transfer")
from rq1 import OUT, SUTS  # noqa: E402
from transfer import failures, margin, ministral_dates, model_id  # noqa: E402

CSV = OUT / "generation.csv"
MAX_NEW_TOKENS = 10
BAD_CPUS = {6, 7}   # physical core 12 of this workstation's i9-13900KF segfaults processes (hardware); never run there


def avoid_bad_cpus() -> None:
    ok = os.sched_getaffinity(0) - BAD_CPUS
    if ok:
        os.sched_setaffinity(0, ok)


def _words(s: str) -> list[str]:
    return re.sub(r"[^\w\s]", " ", s.lower()).split()


def map_answer(text: str, options) -> str:
    """The option whose words occur first in text (case-insensitive, punctuation stripped); "other" if none does.
    At equal start positions the longer option wins ("teddy bear" before "teddy")."""
    w = _words(text)
    best = None
    for opt in options:
        ow = _words(opt)
        for i in range(len(w) - len(ow) + 1):
            if w[i:i + len(ow)] == ow:
                key = (i, -len(ow))
                if best is None or key < best[0]:
                    best = (key, opt)
                break
    return best[1] if best else "other"


def check() -> None:
    pope, inet = ("Yes", "No"), ("airplane", "bear", "bicycle", "bird", "boat", "bottle", "car", "cat", "chair", "clock",
                                 "dog", "elephant", "keyboard", "knife", "oven", "truck")
    cases = [("Yes", pope, "Yes"), ("no.", pope, "No"), ("NO", pope, "No"), ("Yes, there is a dog.", pope, "Yes"),
             ("There is no person.", pope, "No"), ("The answer is: yes", pope, "Yes"), ("I cannot tell", pope, "other"),
             ("Nope", pope, "other"), ("dog", inet, "dog"), ("A cat sitting on a chair", inet, "cat"),
             ("**Bird**", inet, "bird"), ("dogs", inet, "other"), ("cars and a truck", inet, "truck"),
             ("airplane.", inet, "airplane"), ("", inet, "other"), ("teddy bear", ("teddy", "teddy bear"), "teddy bear")]
    bad = [(t, map_answer(t, o), e) for t, o, e in cases if map_answer(t, o) != e]
    for t, o, e in cases:
        print(f"{t!r:32} -> {map_answer(t, o)!r}  (expected {e!r})")
    print("all as expected" if not bad else f"MISMATCH: {bad}")


def _load() -> dict:
    return {r["run"]: r for r in pd.read_csv(CSV).to_dict("records")} if CSV.exists() else {}


def _save(rows: dict) -> None:
    tmp = CSV.with_suffix(".tmp")
    pd.DataFrame(list(rows.values())).to_csv(tmp, index=False)
    tmp.replace(CSV)


def main(src: str) -> None:
    import torch
    from mmb.sut.scorer import create_scorer
    F = [f for f in failures() if f["source"] == src]
    rows = _load()
    todo = [f for f in F if f["run"] not in rows]
    if not todo:
        print(src, "complete"); summary(); return
    stored = pd.read_csv(OUT / "transfer.csv")
    stored = stored[stored.target == stored.source].set_index("run")
    dates = ministral_dates()
    scorer = create_scorer(model_id=model_id(src), device="cuda")
    model, tok = scorer._model, scorer.tokenizer
    for k, f in enumerate(todo):
        run, cats = Path(f["run"]), tuple(f["cats"])
        t = cats.index(f["truth"])
        suffix = f["suffix"].format(categories=", ".join(cats))
        if src == "ministral":
            scorer.date = dates[(f["task"], f["item"])]
        r = dict(run=f["run"], task=f["task"], source=src, cls=f["cls"], truth=f["truth"],
                 date=scorer.date if src == "ministral" else None)
        for inp, img_name, q in (("fail", "stage1_on.png", f["q"]), ("seed", "anchor_recon.png", f["q0"])):
            img = Image.open(run / img_name).convert("RGB")
            prompt = q + suffix
            with torch.no_grad():
                inputs = scorer._prepare_inputs(img, prompt)       # the scorer's template path (date pinned)
                out = model.generate(**inputs, do_sample=False, max_new_tokens=MAX_NEW_TOKENS, num_beams=1,
                                     temperature=None, top_p=None, top_k=None)
                gen = tok.decode(out[0][inputs["input_ids"].shape[1]:], skip_special_tokens=True).strip()
                lp = np.asarray(scorer.score_categories_sum_tensor(img, prompt, cats).float().cpu()).ravel()
            score = cats[int(np.argmax(lp))]
            mapped = map_answer(gen, cats)
            r.update({f"gen_{inp}": gen, f"map_{inp}": mapped, f"score_{inp}": score, f"g_{inp}": margin(lp, t),
                      f"agree_{inp}": mapped == score, f"other_{inp}": mapped == "other",
                      f"stored_{inp}": stored.at[f["run"], f"ans_{inp}"] if f["run"] in stored.index else None})
        rows[f["run"]] = r
        if k % 50 == 0:
            print(src, k, len(todo), repr(r["gen_fail"]), r["map_fail"], r["score_fail"], flush=True)
        if k % 100 == 99:
            _save(rows)
    _save(rows)
    del scorer, model; gc.collect(); torch.cuda.empty_cache()
    summary()


def summary() -> None:
    d = pd.read_csv(CSV)
    as_bool = lambda s: s.astype(str).eq("True")
    cols = ["agree_fail", "agree_seed", "other_fail", "other_seed"]
    pct = lambda s: round(100 * as_bool(s).mean(), 1)
    pd.set_option("display.width", 200)
    print(d.groupby(["task", "source", "cls"])[cols].agg(pct).to_string())
    print(d.groupby(["task", "source"])[cols].agg(pct).to_string())
    # the scored answer of the failing input is the failure itself: agreement there = the failure also shows in generation
    print("failing input: generated answer is wrong (!= truth) %:",
          d.groupby(["task", "source"]).apply(lambda g: round(100 * (g.map_fail != g.truth).mean(), 1)).to_dict())
    print("re-scored answer == stored transfer.csv answer % (fail, seed):",
          pct(d.score_fail == d.stored_fail), pct(d.score_seed == d.stored_seed))


if __name__ == "__main__":
    avoid_bad_cpus()
    if "--check" in sys.argv:
        check()
    elif "--summary" in sys.argv:
        summary()
    elif "--source" in sys.argv:
        s = sys.argv[sys.argv.index("--source") + 1]
        if s not in SUTS:
            raise SystemExit(f"--source must be one of {SUTS}")
        main(s)
    else:
        raise SystemExit("use --source <" + "|".join(SUTS) + ">, --summary or --check")
