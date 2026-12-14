"""Transfer of RQ1 failures between models: every confirmed failure (stage-1 failing input: image stage1_on.png and
its question) and its seed (codec reconstruction anchor_recon.png, seed question) is scored by all three SUTs, the
source model included (reproduction check). Canonical scoring: one input at a time, summed label log-probs.

  PYTHONPATH=. python study/transfer/transfer.py        # writes runs/RQ1/analysis/transfer.csv (resumable per target)
"""
from __future__ import annotations

import datetime
import gc
import glob
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from PIL import Image

sys.path.insert(0, "analysis")
from rq1 import ROOT, OUT, SUTS, stage2_class  # noqa: E402

from mmb.sut.scorer import create_scorer  # noqa: E402

CSV = OUT / "transfer.csv"


def failures() -> list[dict]:
    out = []
    for p in sorted(glob.glob(str(ROOT / "runs" / "*" / "*" / "*" / "stage2_isolation.json"))):
        run = Path(p).parent
        cls = stage2_class(str(run))
        if cls not in ("image", "text", "joint"):
            continue
        s = json.loads((run / "stats.json").read_text())
        bp = json.loads((run / "stage1_boundary_pair.json").read_text())
        out.append(dict(run=str(run), task=s["seed_metadata"]["task"], source=s["run_meta"]["sut"], cls=cls,
                        truth=s["truth"], cats=s["categories"], suffix=s["answer_format"], item=s["seed_metadata"]["item"],
                        q0=bp.get("seed_question") or json.loads((run / "stage2_isolation.json").read_text())["seed_question"],
                        q=bp["on"]["text"]))
    return out


def model_id(sut: str) -> str:
    p = next(iter(glob.glob(str(ROOT / "runs" / "*" / sut / "*" / "stats.json"))))
    return json.loads(Path(p).read_text())["config_snapshot"]["sut"]["model_id"]


def ministral_dates() -> dict:
    """Date of Ministral's own run per (task, item): its chat template writes the current date into the system prompt,
    so its scores are reproduced only with the date of the run."""
    out = {}
    for p in glob.glob(str(ROOT / "runs" / "*" / "ministral" / "*" / "stats.json")):
        s = json.loads(Path(p).read_text())
        ts = int(Path(p).parent.name.rsplit("_", 1)[1])
        out[(s["seed_metadata"]["task"], s["seed_metadata"]["item"])] = datetime.datetime.fromtimestamp(ts).strftime("%Y-%m-%d")
    return out


def margin(lp: np.ndarray, t: int) -> float:
    return float(lp[t] - np.max(np.delete(lp, t)))


def main() -> None:
    F = failures()
    dates = ministral_dates()
    done = pd.read_csv(CSV) if CSV.exists() else pd.DataFrame(columns=["target"])
    for target in SUTS:
        if target in set(done.target):
            continue
        scorer = create_scorer(model_id=model_id(target), device="cuda")
        rows = []
        for i, f in enumerate(F):
            run, cats = Path(f["run"]), tuple(f["cats"])
            t = cats.index(f["truth"])
            suffix = f["suffix"].format(categories=", ".join(cats))
            r = dict(run=f["run"], task=f["task"], source=f["source"], target=target, cls=f["cls"], truth=f["truth"])
            if target == "ministral":
                scorer.date = dates[(f["task"], f["item"])]
            for name, img, q in (("seed", "anchor_recon.png", f["q0"]), ("fail", "stage1_on.png", f["q"])):
                with torch.no_grad():
                    lp = scorer.score_categories_sum_tensor(Image.open(run / img).convert("RGB"), q + suffix, cats)
                lp = np.asarray(lp.float().cpu()).ravel()
                r[f"g_{name}"] = margin(lp, t)
                r[f"ans_{name}"] = cats[int(np.argmax(lp))]
            rows.append(r)
            if i % 100 == 0:
                print(target, i, len(F), flush=True)
        done = pd.concat([done, pd.DataFrame(rows)], ignore_index=True)
        done.to_csv(CSV, index=False)
        del scorer; gc.collect(); torch.cuda.empty_cache()
    print("done", len(done))


if __name__ == "__main__":
    main()
