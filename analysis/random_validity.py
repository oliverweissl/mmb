"""Validity of the random-search failures (runs/RQ1_RANDOM) next to MMBA's (runs/RQ1), with the same oracles and rules
as RQ3 (analysis/oracles.py), so that the two searches are compared on VALID failures per seed.

Both arms are judged here by the same CPU pipeline (the GPU belongs to the run queue; CUDA_VISIBLE_DEVICES is emptied
before torch loads):
  - image oracle on the seed (codec reconstruction anchor_recon.png) and the failing input x- (stage1_on.png):
    ImageNet: ConvNeXt-Base, 1000-way probabilities summed into the 16 categories, valid = true category on top
    (oracles.image's rule, re-implemented only to run it on CPU without writing oracles.csv);
    POPE: OWLv2 (base, ensemble) score of "a photo of a <object>", float32 on CPU, threshold recalibrated on the 192
    seed reconstructions of the task exactly as oracles.pope does (accuracy-maximising cut), valid = present/absent
    matches the label;
  - question oracle: oracles.question_norm itself (normalisation, aligned one/two-edit rule, NLI DeBERTa on CPU), run on
    a frame holding both arms' failing questions; rules default (qn_fail_ok) and lenient (qn_fail_ok_lenient).
valid = image oracle keeps the truth on x- AND the question rule holds (review3.table's definition).
Population (RQ3 base): paired seeds (finished in both arms, runs/RQ1_RANDOM/analysis/baseline_pairs.csv from
analysis/baseline.py) whose seed reconstruction the image oracle judges correctly; failure = boundary pair found.
Per model x task and arm: failures in the base, share valid (default, lenient), valid-failure rate per base seed with
95% Wilson CI; exact McNemar on "valid failure found" paired on seeds, Holm over the cells present.
Check: the MMBA verdicts of this CPU pipeline against the stored ones in runs/RQ1/analysis/oracles.csv (GPU, fp16 OWLv2).

  PYTHONPATH=. taskset -c 0-3,8-31 python analysis/random_validity.py   # re-run as more random cells finish (cached)
Outputs: runs/RQ1_RANDOM/analysis/validity_inputs.csv (one row per judged failure, both arms),
         runs/RQ1_RANDOM/analysis/validity.csv (per cell), validity_img_cache.json (image scores by file).
"""
from __future__ import annotations

import os
os.environ["CUDA_VISIBLE_DEVICES"] = ""          # CPU only, before torch is imported
import json  # noqa: E402
import sys  # noqa: E402
from pathlib import Path  # noqa: E402

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import torch  # noqa: E402
from PIL import Image  # noqa: E402
from scipy.stats import binomtest  # noqa: E402

sys.path.insert(0, "analysis")
import oracles  # noqa: E402
from baseline import holm  # noqa: E402
from rq1 import SUTS, TASKS, wilson  # noqa: E402

OUTR = Path("runs/RQ1_RANDOM/analysis")
CACHE = OUTR / "validity_img_cache.json"
ARMS = ("mmba", "random")
torch.set_num_threads(min(24, len(os.sched_getaffinity(0))))


def rows() -> tuple[pd.DataFrame, pd.DataFrame]:
    """Paired seeds (from baseline.py) and one row per failure of either arm with the inputs the oracles judge."""
    p = pd.read_csv(OUTR / "baseline_pairs.csv")
    fails = []
    for a in ARMS:
        for r in p[p[f"found_{a}"].astype(bool)].itertuples():
            run = Path(getattr(r, f"run_{a}"))
            s = json.loads((run / "stats.json").read_text())
            bp = json.loads((run / "stage1_boundary_pair.json").read_text())
            fails.append(dict(arm=a, task=r.task, sut=r.sut, item=r.item, run=str(run), truth=s["truth"],
                              q_seed=s["seed_metadata"]["prompt_template"] if r.task == "pope" else s["prompt_template"],
                              q_fail=bp["on"]["text"], q_wit=None, img_wit=None,
                              protect=json.dumps(s["seed_metadata"].get("protect_words", []))))
    return p, pd.DataFrame(fails)


def image_scores(p: pd.DataFrame, f: pd.DataFrame) -> tuple[dict, dict]:
    """Image-oracle verdict per seed item (by task) and per failing input (by run): True = truth kept."""
    cache = json.loads(CACHE.read_text()) if CACHE.exists() else {}
    seeds = {}   # (task, item) -> (anchor path, seed question, truth)
    for r in p.itertuples():
        run = Path(r.run_random)
        if (r.task, r.item) not in seeds:
            s = json.loads((run / "stats.json").read_text())
            seeds[(r.task, r.item)] = (str(run / "anchor_recon.png"), s["seed_metadata"]["prompt_template"], s["truth"])
    seed_ok, fail_ok = {}, {}
    # ImageNet: ConvNeXt-Base summed into the 16 categories (oracles.image)
    import torchvision.models as tvm
    cats = json.loads(oracles.GEIRHOS.read_text()); names = list(cats)
    M = torch.zeros(1000, len(names))
    for j, c in enumerate(names):
        M[cats[c], j] = 1
    w = tvm.ConvNeXt_Base_Weights.IMAGENET1K_V1
    net = tvm.convnext_base(weights=w).eval(); tf = w.transforms()

    @torch.no_grad()
    def top(path):
        k = "convnext|" + path
        if k not in cache:
            cache[k] = names[int((net(tf(Image.open(path).convert("RGB")).unsqueeze(0)).softmax(-1)[0] @ M).argmax())]
        return cache[k]
    for (t, it), (a, q, tr) in seeds.items():
        if t == "imagenet":
            seed_ok[(t, it)] = top(a) == tr
    for r in f[f.task == "imagenet"].itertuples():
        fail_ok[r.run] = top(str(Path(r.run) / "stage1_on.png")) == r.truth
    CACHE.write_text(json.dumps(cache))
    del net
    # POPE: OWLv2 float32 on CPU, threshold recalibrated on the seed reconstructions (oracles.pope's procedure)
    if (f.task == "pope").any() or any(t == "pope" for t, _ in seeds):
        from transformers import Owlv2ForObjectDetection, Owlv2Processor
        mid = "google/owlv2-base-patch16-ensemble"
        proc = Owlv2Processor.from_pretrained(mid); owl = Owlv2ForObjectDetection.from_pretrained(mid).eval()

        @torch.no_grad()
        def score(path, obj):
            k = f"owlv2|{obj}|{path}"
            if k not in cache:
                x = proc(text=[[f"a photo of a {obj}"]], images=Image.open(path).convert("RGB"), return_tensors="pt")
                cache[k] = float(owl(**x).logits[0, :, 0].sigmoid().max())
                if len(cache) % 25 == 0:
                    CACHE.write_text(json.dumps(cache)); print("  image scores cached:", len(cache), flush=True)
            return cache[k]
        # all 192 POPE seed items (from MMBA, every item has a run), as in oracles.pope
        allseeds = {}
        for sp in sorted(Path("runs/RQ1/runs/pope").glob("*/*/stats.json")):
            s = json.loads(sp.read_text()); it = s["seed_metadata"]["item"]
            allseeds.setdefault(it, (str(sp.parent / "anchor_recon.png"), s["seed_metadata"]["prompt_template"], s["truth"]))
        sd = pd.DataFrame([dict(item=k, truth=t, score=score(a, oracles.pope_object(q))) for k, (a, q, t) in allseeds.items()])
        y = (sd.truth == "Yes").to_numpy(); cand = np.unique(sd.score)
        acc = np.array([((sd.score >= c).to_numpy() == y).mean() for c in cand])
        thr = float(cand[acc.argmax()])
        calib = dict(threshold=thr, seed_accuracy=float(acc.max()), n_seeds=len(sd))
        (OUTR / "validity_pope_calibration.json").write_text(json.dumps(calib, indent=1)); print("POPE calibration (CPU):", calib)
        for (t, it), (a, q, tr) in seeds.items():
            if t == "pope":
                seed_ok[(t, it)] = (score(a, oracles.pope_object(q)) >= thr) == (tr == "Yes")
        for r in f[f.task == "pope"].itertuples():
            fail_ok[r.run] = (score(str(Path(r.run) / "stage1_on.png"), oracles.pope_object(r.q_seed)) >= thr) == (r.truth == "Yes")
        CACHE.write_text(json.dumps(cache))
    return seed_ok, fail_ok


def question(f: pd.DataFrame) -> pd.DataFrame:
    """oracles.question_norm on the failing questions of both arms (its base()/save() redirected to this frame)."""
    box = {}
    oracles.base = lambda: f.copy()
    oracles.save = lambda df: box.setdefault("df", df)
    oracles.question_norm(cols=("fail",))
    return box["df"]


def main() -> None:
    p, f = rows()
    seed_ok, fail_ok = image_scores(p, f)
    f = question(f)
    f["img_seed_top1"] = [seed_ok[(t, i)] for t, i in zip(f.task, f.item)]
    f["img_fail_top1"] = f.run.map(fail_ok)
    B = lambda s: s.astype(str).str.lower() == "true"
    f["valid"] = B(f.img_fail_top1) & B(f.qn_fail_ok)
    f["valid_lenient"] = B(f.img_fail_top1) & B(f.qn_fail_ok_lenient)
    f.to_csv(OUTR / "validity_inputs.csv", index=False)

    # check against the stored MMBA verdicts (GPU pipeline)
    o = pd.read_csv(oracles.OUT / "oracles.csv")[["run", "img_fail_top1", "qn_fail_ok"]]
    m = f[f.arm == "mmba"].merge(o, on="run", suffixes=("", "_stored"))
    print(f"check vs stored MMBA verdicts (n = {len(m)}): image oracle agrees "
          f"{100 * (B(m.img_fail_top1) == B(m.img_fail_top1_stored)).mean():.1f}%, question rule agrees "
          f"{100 * (B(m.qn_fail_ok) == B(m.qn_fail_ok_stored)).mean():.1f}%")

    v = {(a, r): (val, vl) for a, r, val, vl in zip(f.arm, f.run, f.valid, f.valid_lenient)}
    out = []
    for t in TASKS:
        for s in SUTS:
            g = p[(p.task == t) & (p.sut == s)].copy()
            if not len(g):
                continue
            g = g[[seed_ok[(t, i)] for i in g.item]]
            r = dict(task=t, sut=s, n_paired=int(len(p[(p.task == t) & (p.sut == s)])), n_base=len(g))
            for a in ARMS:
                fd = g[f"found_{a}"].astype(bool)
                val = np.array([fd_ and v[(a, run)][0] for fd_, run in zip(fd, g[f"run_{a}"])], bool)
                vlen = np.array([fd_ and v[(a, run)][1] for fd_, run in zip(fd, g[f"run_{a}"])], bool)
                g[f"valid_{a}"] = val
                k, n = int(fd.sum()), len(g)
                lo, hi = wilson(int(val.sum()), n)
                r.update({f"fail_{a}": 100 * k / n, f"share_valid_{a}": 100 * val.sum() / k if k else np.nan,
                          f"share_valid_lenient_{a}": 100 * vlen.sum() / k if k else np.nan,
                          f"vfail_{a}": 100 * val.sum() / n, f"vfail_{a}_lo": 100 * lo, f"vfail_{a}_hi": 100 * hi,
                          f"vfail_lenient_{a}": 100 * vlen.sum() / n})
            b = int((g.valid_mmba & ~g.valid_random).sum()); c = int((~g.valid_mmba & g.valid_random).sum())
            r.update(b=b, c=c, p=1.0 if b + c == 0 else float(binomtest(min(b, c), b + c, 0.5).pvalue))
            out.append(r)
    d = pd.DataFrame(out)
    d["p_holm"] = holm(d.p.tolist())
    d.to_csv(OUTR / "validity.csv", index=False)
    for r in d.itertuples():
        print(f"{r.task:8s} {r.sut:9s} paired {r.n_paired}, base {r.n_base} | McNemar valid failures b={r.b} (mmba only) "
              f"c={r.c} (random only) p={r.p:.3g} p_holm={r.p_holm:.3g}")
        for a in ARMS:
            print(f"   {a:6s} fail {getattr(r, 'fail_' + a):.0f}% | valid share {getattr(r, 'share_valid_' + a):.0f}% "
                  f"(lenient {getattr(r, 'share_valid_lenient_' + a):.0f}%) | valid-failure rate "
                  f"{getattr(r, 'vfail_' + a):.0f}% [{getattr(r, 'vfail_' + a + '_lo'):.0f}, {getattr(r, 'vfail_' + a + '_hi'):.0f}]"
                  f" (lenient {getattr(r, 'vfail_lenient_' + a):.0f}%)")
    print(f"-> {OUTR / 'validity.csv'}, {OUTR / 'validity_inputs.csv'}")


if __name__ == "__main__":
    main()
