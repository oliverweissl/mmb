"""Matched-margin control baseline: do the five meaningless controls BREAK the passing input x+ of a boundary pair as often
as they REPAIR the failing input x-, at a similar margin |g|?

The stability test of the paper calls a failure flaky when a control repairs x-. x- lies close to the boundary, so any
small change might flip it. Reference: the same controls on x+ (stage1_off.png + the "off" question), the other end of the
same bisection. All RQ1 failures (transfer.failures()), all six sut x task.
  - controls are imported: remedy.image_noise / image_shift / text_ctrl, triage_more.lower_first / double_space;
  - scoring is the canonical one-input-at-a-time path of deep.py / triage_more.py, Ministral at the date of its run;
  - 7 calls per failure: x+ alone (must reproduce the stored margin), x+ under the 5 controls, x- alone (must reproduce it
    too). x- under the controls is already in remedy.csv and triage_more.csv.

  PYTHONPATH=. taskset -c 0-3,8-31 python study/matched/matched.py --check               # CPU: files, configs, controls
  PYTHONPATH=. taskset -c 0-3,8-31 python study/matched/matched.py --only qwen__pope [--limit N]   # GPU, one per process
Shards: runs/RQ1/analysis/matched/<sut>__<task>.csv, saved after every failure; a restart skips finished rows.
Analysis: analysis/matched.py (CPU).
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
for d in ("analysis", "study/deep", "study/remedy", "study/transfer", "study/sensitivity", "study/triage_more"):
    sys.path.insert(0, d)
from remedy import avoid_bad_cpus, image_noise, image_shift, text_ctrl  # noqa: E402
from triage_more import double_space, lower_first  # noqa: E402

ROOT = Path("runs/RQ1")
SHARDS = ROOT / "analysis" / "matched"
CONTROLS = {"image_noise": (image_noise, None), "image_shift": (image_shift, None), "text_ctrl": (None, text_ctrl),
            "lower_first": (None, lower_first), "double_space": (None, double_space)}
TOL = 1e-3


def load(rp: Path, side: str) -> tuple[Image.Image, str]:
    bp = json.loads((rp / "stage1_boundary_pair.json").read_text())
    return Image.open(rp / f"stage1_{side}.png").convert("RGB"), bp[side]["text"]


def row(tester, f: dict) -> dict:
    from deep import _score_rendered
    rp = Path(f["run"])
    bp = json.loads((rp / "stage1_boundary_pair.json").read_text())
    truth, cats = tester._truth_idx, tester._current_categories
    r = dict(run=f["run"], sut=f["source"], task=f["task"], cls=f["cls"], truth=f["truth"],
             g_on_stored=float(bp["on"]["g"]), g_off_stored=float(bp["off"]["g"]),
             lam_on=float(bp["lam_on"]), lam_off=float(bp["lam_off"]))
    im, q = load(rp, "on")
    r["g_on"], a = _score_rendered(tester, im, q)
    r["wrong_on"] = a != truth
    im, q = load(rp, "off")
    r["g_off"], a = _score_rendered(tester, im, q)
    r["wrong_off"] = a != truth
    r["repro"] = abs(r["g_on"] - r["g_on_stored"]) <= TOL and abs(r["g_off"] - r["g_off_stored"]) <= TOL
    for c, (fi, fq) in CONTROLS.items():
        im2, q2 = fi(im) if fi else im, fq(q) if fq else q
        g, a = _score_rendered(tester, im2, q2)
        r.update({f"g_off_{c}": g, f"ans_off_{c}": cats[a], f"flip_off_{c}": a != truth,
                  f"changed_off_{c}": bool(q2 != q or (fi is not None and np.any(np.asarray(im2) != np.asarray(im))))})
    return r


def run(only: str, limit: int | None) -> None:
    import torch
    from deep import _save, run_seed, setup
    from sensitivity import prepare
    from transfer import failures
    sut, task = only.split("__")
    shard = SHARDS / f"{only}.csv"
    rows = pd.read_csv(shard).to_dict("records") if shard.exists() else []
    seen = {r["run"] for r in rows}
    todo = [f for f in failures() if f["source"] == sut and f["task"] == task and f["run"] not in seen]
    todo = todo[:limit] if limit else todo
    if not todo:
        print(only, "complete", len(rows)); return
    comp, seeds, tester = setup(only)
    cfg = tester._config
    assert not cfg.sut.batched_scoring and cfg.image.decode_batch_size == 1, "scoring must be canonical"
    for i, f in enumerate(todo):
        seed = run_seed(comp, seeds, Path(f["run"]))
        with torch.no_grad():
            prepare(tester, seed)
            r = row(tester, f)
        rows.append(r)
        _save(rows, shard)
        print(only, i + 1, len(todo), r["cls"], f"g- {r['g_on']:.3f} g+ {r['g_off']:.3f} repro {r['repro']}",
              "broken by", [c for c in CONTROLS if r[f"flip_off_{c}"]], flush=True)
    del tester, comp, seeds; gc.collect(); torch.cuda.empty_cache()
    print("done", only, len(rows), "not reproduced:", sum(not r["repro"] for r in rows))


def check() -> None:
    """CPU: inputs exist, stored margins have the right sign, the x- control results exist, every control changes x+."""
    from transfer import failures
    F = failures()
    out = dict(failures=len(F), missing_files=0, wrong_sign=0, no_x_minus_controls=0)
    a = ROOT / "analysis"
    have = set(pd.read_csv(a / "remedy.csv").run) & set(pd.read_csv(a / "triage_more.csv").run)
    unchanged = {c: 0 for c in CONTROLS}
    for f in F:
        rp = Path(f["run"])
        if not all((rp / x).exists() for x in ("stage1_on.png", "stage1_off.png", "stage1_boundary_pair.json")):
            out["missing_files"] += 1; continue
        bp = json.loads((rp / "stage1_boundary_pair.json").read_text())
        out["wrong_sign"] += not (bp["on"]["g"] < 0 <= bp["off"]["g"])
        out["no_x_minus_controls"] += f["run"] not in have
        im, q = load(rp, "off")
        for c, (fi, fq) in CONTROLS.items():
            unchanged[c] += (np.array_equal(np.asarray(fi(im)), np.asarray(im)) if fi else fq(q) == q)
    cells = pd.DataFrame(F).groupby(["source", "task"]).size().to_dict()
    print(out, "\ncontrol leaves x+ unchanged:", unchanged, "\nfailures per sut x task:", cells,
          "\nshards:", {p.stem: len(pd.read_csv(p)) for p in sorted(SHARDS.glob("*.csv"))})


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--only", help="sut__task (GPU, one per process)")
    ap.add_argument("--limit", type=int, default=None)
    ap.add_argument("--check", action="store_true")
    a = ap.parse_args()
    avoid_bad_cpus()
    if a.check:
        check()
    elif a.only:
        run(a.only, a.limit)
    else:
        raise SystemExit("give --only sut__task or --check")


if __name__ == "__main__":
    main()
