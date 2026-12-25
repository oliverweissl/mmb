"""Isolated-witness triage: validity and stability of the minimal stage-2 witness x^-_m of the image- and text-driven RQ1
failures (the responsible part at its smallest failing strength, the other part clean), next to the failing input x-.
Witness, as stored by stage 2 (bisections[part].on, other = "zero"):
  image-driven: stage2_image_zero_on.png + the seed question;  text-driven: stage2_text_zero_on.png (the seed
  reconstruction) + the witness question.
Joint failures have no such witness (neither part fails alone).
Stability (GPU): the witness is scored alone (must reproduce the stored margin) and under the five controls of
matched.CONTROLS; 6 calls per failure. Same scoring path as triage_more (deep._score_rendered, Ministral at its run date).
Validity (no new work): oracles.csv img_wit_top1 (image-driven; the question is the seed's) / qn_wit_ok (text-driven; the
image is the seed's). Boundary values from triage_more.csv; both on the RQ3 base (image oracle right on the seed).

  PYTHONPATH=. taskset -c 0-3,8-31 python study/triage_more/witness.py --check | --only qwen__pope [--limit N] | --summary
Shards runs/RQ1/analysis/triage_witness/<sut>__<task>.csv; summary -> runs/RQ1/analysis/triage_witness.csv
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
for d in ("analysis", "study/deep", "study/remedy", "study/transfer", "study/sensitivity", "study/triage_more", "study/matched"):
    sys.path.insert(0, d)
from matched import CONTROLS, TOL  # noqa: E402
from remedy import avoid_bad_cpus  # noqa: E402
from witness_text import scored_witness, witness_question  # noqa: E402

OUT = Path("runs/RQ1/analysis")
SHARDS = OUT / "triage_witness"


def _b(s: pd.Series) -> pd.Series:
    return s.astype(str).str.lower().eq("true")


def todo_list() -> list[dict]:
    from transfer import failures
    return [f for f in failures() if f["cls"] in ("image", "text")]


def witness(f: dict) -> tuple[Image.Image, str, float]:
    rp = Path(f["run"])
    b = next(x for x in json.loads((rp / "stage2_isolation.json").read_text())["bisections"]
             if x["part"] == f["cls"] and x["other"] == "zero" and x["confirmed"])
    q = witness_question(rp, f["cls"])          # the question that was scored, not the stored one
    return Image.open(rp / f"stage2_{f['cls']}_zero_on.png").convert("RGB"), q, float(b["on"]["g"])


def joint_images(only: str) -> None:
    """GPU check for the image witnesses of the joint failures: the saved image, with the question that was scored next to
    it, must give the stored margin (the image- and text-driven witnesses are covered by repro in run())."""
    import torch
    from deep import _score_rendered, run_seed, setup
    from sensitivity import prepare
    from transfer import failures
    sut, task = only.split("__")
    comp, seeds, tester = setup(only)
    d = []
    for f in (f for f in failures() if f["cls"] == "joint" and f["source"] == sut and f["task"] == task):
        rp = Path(f["run"])
        with torch.no_grad():
            prepare(tester, run_seed(comp, seeds, rp))
            g, _ = _score_rendered(tester, Image.open(rp / "stage2_image_fixed_on.png").convert("RGB"), witness_question(rp, "image"))
        d.append((rp.name, abs(g - float(scored_witness(rp, "image").g))))
    print("joint image witnesses", only, len(d), "not reproduced:", [x for x in d if x[1] > TOL], flush=True)


def run(only: str, limit: int | None) -> None:
    import torch
    from deep import _save, _score_rendered, run_seed, setup
    from sensitivity import prepare
    sut, task = only.split("__")
    shard = SHARDS / f"{only}.csv"
    rows = pd.read_csv(shard).to_dict("records") if shard.exists() else []
    seen = {r["run"] for r in rows}
    todo = [f for f in todo_list() if f["source"] == sut and f["task"] == task and f["run"] not in seen]
    todo = todo[:limit] if limit else todo
    if not todo:
        print(only, "complete", len(rows)); return
    comp, seeds, tester = setup(only)
    for i, f in enumerate(todo):
        seed = run_seed(comp, seeds, Path(f["run"]))
        im, q, g0 = witness(f)
        with torch.no_grad():
            prepare(tester, seed)
            truth = tester._truth_idx
            g, a = _score_rendered(tester, im, q)
            r = dict(run=f["run"], sut=sut, task=task, cls=f["cls"], g_wit_stored=g0, g_wit=g, wrong_wit=a != truth,
                     repro=abs(g - g0) <= TOL)
            for c, (fi, fq) in CONTROLS.items():
                g, a = _score_rendered(tester, fi(im) if fi else im, fq(q) if fq else q)
                r.update({f"g_wit_{c}": g, f"ok_wit_{c}": a == truth})
        rows.append(r)
        _save(rows, shard)
        print(only, i + 1, len(todo), r["cls"], f"g {r['g_wit']:.3f} repro {r['repro']}", "repaired by",
              [c for c in CONTROLS if r[f"ok_wit_{c}"]], flush=True)
    del tester, comp, seeds; gc.collect(); torch.cuda.empty_cache()
    print("done", only, len(rows), "not reproduced:", sum(not r["repro"] for r in rows))


def check() -> None:
    F = todo_list()
    q_clean = im_clean = neg = 0
    for f in F:
        im, q, g = witness(f)
        neg += g < 0
        if f["cls"] == "image":
            q_clean += q == f["q0"]
        else:
            im_clean += np.array_equal(np.asarray(im), np.asarray(Image.open(Path(f["run"]) / "anchor_recon.png").convert("RGB")))
    n = pd.Series([f["cls"] for f in F]).value_counts().to_dict()
    print(dict(failures=len(F), by_class=n, witness_margin_negative=neg, image_witness_has_seed_question=q_clean,
               text_witness_has_seed_image=im_clean))
    print(pd.DataFrame(F).groupby(["task", "source", "cls"]).size().unstack(fill_value=0).to_string())


def summary() -> None:
    from rq1 import wilson
    w = pd.concat([pd.read_csv(p) for p in sorted(SHARDS.glob("*__*.csv"))], ignore_index=True)
    o = pd.read_csv(OUT / "oracles.csv")[["run", "img_seed_top1", "img_wit_top1", "qn_wit_ok"]]
    t = pd.read_csv(OUT / "triage_more.csv")[["run", "valid", "stable5"] + [f"ok_fail_{c}" for c in CONTROLS]]
    df = w.merge(o, on="run", validate="1:1").merge(t, on="run", validate="1:1")
    print(f"{len(df)} witnesses; not reproduced {int((~_b(df.repro)).sum())}; not wrong alone {int((~_b(df.wrong_wit)).sum())}")
    ow, of = [f"ok_wit_{c}" for c in CONTROLS], [f"ok_fail_{c}" for c in CONTROLS]
    for c in ow + of + ["valid", "stable5"]:
        df[c] = _b(df[c])
    df["act5"] = df.valid & df.stable5
    df["valid_wit"] = np.where(df.cls == "image", _b(df.img_wit_top1), _b(df.qn_wit_ok))
    df["stable5_wit"] = ~df[ow].any(axis=1)
    df["act5_wit"] = df.valid_wit & df.stable5_wit
    df["mean_rep"], df["mean_rep_wit"] = df[of].mean(axis=1), df[ow].mean(axis=1)
    df["base"] = _b(df.img_seed_top1)
    df.to_csv(OUT / "triage_witness.csv", index=False)
    ok = df[df.base]

    def pct(m):
        lo, hi = wilson(int(m.sum()), len(m))
        return f"{100 * m.mean():.0f} [{100 * max(lo, 0):.0f},{100 * min(hi, 1):.0f}]"

    rows = []
    for (task, cls, sut), g in [*ok.groupby(["task", "cls", "sut"]), *(((a, b, "all"), g) for (a, b), g in ok.groupby(["task", "cls"]))]:
        r = dict(task=task, cls=cls, sut=sut, n=len(g))
        for k in ("valid", "stable5", "act5"):
            r[k], r[f"{k}_wit"] = pct(g[k]), pct(g[f"{k}_wit"])
        r["stable_only_x-/only_wit"] = f"{int((g.stable5 & ~g.stable5_wit).sum())}/{int((~g.stable5 & g.stable5_wit).sum())}"
        r["mean_rep"], r["mean_rep_wit"] = round(100 * g.mean_rep.mean()), round(100 * g.mean_rep_wit.mean())
        for c in CONTROLS:
            r[c] = f"{100 * g[f'ok_fail_{c}'].mean():.0f}/{100 * g[f'ok_wit_{c}'].mean():.0f}"
        rows.append(r)
    pd.set_option("display.width", 320); pd.set_option("display.max_columns", 40)
    print("% [Wilson 95%] on the RQ3 base; *_wit = isolated witness, else x-; controls: % repaired x- / witness")
    print(pd.DataFrame(rows).sort_values(["task", "cls", "sut"]).to_string(index=False))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--only"); ap.add_argument("--limit", type=int, default=None)
    ap.add_argument("--check", action="store_true"); ap.add_argument("--joint-image"); ap.add_argument("--summary", action="store_true")
    a = ap.parse_args()
    avoid_bad_cpus()
    if a.check:
        check()
    elif a.summary:
        summary()
    elif a.joint_image:
        joint_images(a.joint_image)
    elif a.only:
        run(a.only, a.limit)
    else:
        raise SystemExit("give --only sut__task, --check or --summary")


if __name__ == "__main__":
    main()
