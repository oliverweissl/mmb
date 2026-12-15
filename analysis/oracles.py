"""Automated validity oracles for the RQ1 failures: does the ground truth still hold for the failing input?

Independent, non-VLM oracles, applied to the seed (codec reconstruction anchor_recon.png, seed question) and the failing
input x- (stage1_on.png, its question); for image-driven / joint failures also to the isolated image witness
(stage2_image_zero_on.png / stage2_image_fixed_on.png), for text-driven / joint failures to the isolated question witness.
  image  ImageNet: torchvision ConvNeXt-Base (ImageNet-1k), 1000-way probabilities summed into the 16 categories
         (study/seeds/geirhos16.json); valid = the true category is top among the 16; also top-5: a class of the true
         category is among the 1000-way top-5.
         POPE: OWLv2 (base, ensemble) open-vocabulary detection of the queried object, score = best box; threshold
         calibrated on the seed reconstructions (labelled); valid = present/absent matches the label.
  question  key words intact (look-alike characters mapped back) and mutual entailment of seed and failing question
         by an NLI cross-encoder (DeBERTa-v3-base, MNLI/SNLI).

  PYTHONPATH=. python analysis/oracles.py image|pope|question|report   # runs/RQ1/analysis/oracles.csv (one row per failure)
"""
from __future__ import annotations

import gc
import json
import re
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from PIL import Image

sys.path.insert(0, "analysis")
from rq1 import ROOT, OUT, SUTS, TASKS  # noqa: E402
from rq2 import collect, key_words_intact, readable  # noqa: E402

CSV = OUT / "oracles.csv"
GEIRHOS = Path("study/seeds/geirhos16.json")
DEV = "cuda"


def base() -> pd.DataFrame:
    """One row per confirmed failure with the inputs the oracles look at."""
    if CSV.exists():
        return pd.read_csv(CSV)
    f = collect()
    rows = []
    for r in f.itertuples():
        run = Path(r.run)
        s = json.loads((run / "stats.json").read_text())
        s2 = json.loads((run / "stage2_isolation.json").read_text())
        bp = json.loads((run / "stage1_boundary_pair.json").read_text())
        bis = {b["part"]: b for b in s2["bisections"]}
        img_w = {"image": "stage2_image_zero_on.png", "joint": "stage2_image_fixed_on.png"}.get(r.cls)
        rows.append(dict(run=r.run, task=r.task, sut=r.sut, cls=r.cls, truth=r.truth, item=r.item,
                         q_seed=s2["seed_question"], q_fail=bp["on"]["text"],
                         q_wit=bis["text"]["on"]["text"] if "text" in bis and r.cls in ("text", "joint") else None,
                         img_wit=img_w if img_w and (run / img_w).exists() else None,
                         protect=json.dumps(s["seed_metadata"].get("protect_words", []))))
    return pd.DataFrame(rows)


def save(df: pd.DataFrame) -> None:
    df.to_csv(CSV, index=False)


def free(*models) -> None:
    for m in models:
        del m
    gc.collect(); torch.cuda.empty_cache()


# ---------------------------------------------------------------- (a) ImageNet

def image() -> None:
    import torchvision.models as tvm
    df = base()
    cats = json.loads(GEIRHOS.read_text())
    names = list(cats)
    M = torch.zeros(1000, len(names))
    for j, c in enumerate(names):
        M[cats[c], j] = 1
    w = tvm.ConvNeXt_Base_Weights.IMAGENET1K_V1
    net = tvm.convnext_base(weights=w).eval().to(DEV)
    tf = w.transforms()
    fine2cat = {i: c for c, idx in cats.items() for i in idx}

    @torch.no_grad()
    def judge(path: Path, truth: str):
        p = net(tf(Image.open(path).convert("RGB")).unsqueeze(0).to(DEV)).softmax(-1).float().cpu()[0]
        agg = p @ M
        top5 = [fine2cat.get(int(i)) for i in p.topk(5).indices]
        return names[int(agg.argmax())] == truth, truth in top5, float(agg[names.index(truth)])

    m = df.task == "imagenet"
    for i in df.index[m]:
        run, t = Path(df.at[i, "run"]), df.at[i, "truth"]
        for col, f in (("seed", "anchor_recon.png"), ("fail", "stage1_on.png"), ("wit", df.at[i, "img_wit"])):
            if isinstance(f, str):
                df.loc[i, [f"img_{col}_top1", f"img_{col}_top5", f"img_{col}_p"]] = judge(run / f, t)
    free(net)
    save(df)


# ---------------------------------------------------------------- (b) POPE

def pope_object(q: str) -> str:
    m = re.match(r"\s*is there an? (.+?) in the \w+\??\s*$", q, re.I)
    assert m, q
    return m.group(1)


def pope() -> None:
    from transformers import Owlv2ForObjectDetection, Owlv2Processor
    df = base()
    mid = "google/owlv2-base-patch16-ensemble"
    proc = Owlv2Processor.from_pretrained(mid)
    net = Owlv2ForObjectDetection.from_pretrained(mid, torch_dtype=torch.float16).eval().to(DEV)

    @torch.no_grad()
    def score(path: Path, obj: str) -> float:
        x = proc(text=[[f"a photo of a {obj}"]], images=Image.open(path).convert("RGB"), return_tensors="pt").to(DEV)
        x["pixel_values"] = x["pixel_values"].half()
        return float(net(**x).logits[0, :, 0].float().sigmoid().max())

    # seeds: every POPE run's codec reconstruction (all runs, failing or not), one per item
    seeds = {}
    for p in sorted(ROOT.glob("runs/pope/*/*/stats.json")):
        s = json.loads(p.read_text())
        item = s["seed_metadata"]["item"]
        if item not in seeds:
            seeds[item] = (p.parent / "anchor_recon.png", s["seed_metadata"]["prompt_template"], s["truth"])
    sd = pd.DataFrame([dict(item=k, truth=t, score=score(a, pope_object(q))) for k, (a, q, t) in seeds.items()])
    y = (sd.truth == "Yes").to_numpy()
    cand = np.unique(sd.score)
    acc = np.array([((sd.score >= c).to_numpy() == y).mean() for c in cand])
    thr = float(cand[acc.argmax()])
    # 5-fold cross-validated accuracy of the calibration (threshold fit on 4/5, applied to 1/5)
    rng = np.random.default_rng(0); fold = rng.permutation(len(sd)) % 5; cv = []
    for k in range(5):
        tr, te = sd[fold != k], sd[fold == k]
        c = np.unique(tr.score); a = [((tr.score >= x).to_numpy() == (tr.truth == "Yes").to_numpy()).mean() for x in c]
        cv.append(((te.score >= c[int(np.argmax(a))]).to_numpy() == (te.truth == "Yes").to_numpy()).mean())
    calib = dict(threshold=thr, seed_accuracy=float(acc.max()), seed_accuracy_cv5=float(np.mean(cv)), n_seeds=len(sd),
                 seed_accuracy_yes=float((sd.score[y] >= thr).mean()), seed_accuracy_no=float((sd.score[~y] < thr).mean()))
    (OUT / "oracles_pope_calibration.json").write_text(json.dumps(calib, indent=1))
    print(calib)

    m = df.task == "pope"
    for i in df.index[m]:
        run, t = Path(df.at[i, "run"]), df.at[i, "truth"]
        obj = pope_object(df.at[i, "q_seed"])
        for col, f in (("seed", "anchor_recon.png"), ("fail", "stage1_on.png"), ("wit", df.at[i, "img_wit"])):
            if isinstance(f, str):
                sc = score(run / f, obj)
                df.loc[i, f"img_{col}_p"] = sc
                df.loc[i, f"img_{col}_top1"] = (sc >= thr) == (t == "Yes")
    free(net)
    save(df)


# ---------------------------------------------------------------- (c) question

def question() -> None:
    from transformers import AutoModelForSequenceClassification, AutoTokenizer
    df = base()
    mid = "cross-encoder/nli-deberta-v3-base"
    tok = AutoTokenizer.from_pretrained(mid)
    net = AutoModelForSequenceClassification.from_pretrained(mid).eval()   # CPU: small, and the GPU is shared
    lab = {v.lower(): k for k, v in net.config.id2label.items()}

    @torch.no_grad()
    def nli(a: list[str], b: list[str]) -> np.ndarray:
        out = []
        for k in range(0, len(a), 64):
            x = tok(a[k:k + 64], b[k:k + 64], return_tensors="pt", padding=True, truncation=True)
            out.append(net(**x).logits.softmax(-1).float().numpy())
        return np.concatenate(out)

    for col in ("fail", "wit"):
        m = df[f"q_{col}"].notna()
        q0 = df.loc[m, "q_seed"].tolist()
        q = [readable(x) for x in df.loc[m, f"q_{col}"]]   # what a reader sees: look-alikes mapped, zero-width dropped
        p1, p2 = nli(q0, q), nli(q, q0)
        e1, e2 = p1[:, lab["entailment"]], p2[:, lab["entailment"]]
        c = np.maximum(p1[:, lab["contradiction"]], p2[:, lab["contradiction"]])
        df.loc[m, f"q_{col}_key"] = [key_words_intact(x, json.loads(p)) for x, p in zip(df.loc[m, f"q_{col}"], df.loc[m, "protect"])]
        df.loc[m, f"q_{col}_ent"] = np.minimum(e1, e2)
        df.loc[m, f"q_{col}_ok"] = df.loc[m, f"q_{col}_key"].astype(bool) & (np.minimum(e1, e2) > 0.5)
        # lenient: key words intact and neither direction a contradiction (the NLI model penalises typos as neutral)
        df.loc[m, f"q_{col}_ok_lenient"] = df.loc[m, f"q_{col}_key"].astype(bool) & (c < 0.5)
    free(net)
    save(df)


# ---------------------------------------------------------------- report

def transfers(df: pd.DataFrame) -> pd.Series:
    """A failure transfers if another model answers its seed correctly and its failing input wrongly."""
    t = pd.read_csv(OUT / "transfer.csv")
    t = t[(t.target != t.source)]
    hit = (t.ans_seed == t.truth) & (t.ans_fail != t.truth)
    return df.run.map(hit.groupby(t.run).any()).fillna(False)


def report() -> None:
    df = base()
    df["transfers"] = transfers(df)
    df.to_csv(CSV, index=False)
    has_q = "q_fail_ok" in df
    df["valid_img"] = df.img_fail_top1.astype(bool)
    df["valid"] = df.valid_img & (df.q_fail_ok.astype(bool) if has_q else True)
    pct = lambda x: f"{100 * x.astype(float).mean():.0f}" if len(x) else "--"
    rows = []
    for t in TASKS:
        for s in SUTS:
            g = df[(df.task == t) & (df.sut == s)]
            ok = g[g.img_seed_top1.astype(bool)]        # oracle right on the seed: its verdict on x- is meaningful
            r = dict(task=t, sut=s, n=len(g), seed_ok=pct(g.img_seed_top1), img_valid=pct(g.img_fail_top1),
                     img_valid_seedok=pct(ok.img_fail_top1))
            if t == "imagenet":
                r["img_top5"] = pct(g.img_fail_top5)
            for c in ("image", "text", "joint"):
                h = ok[ok.cls == c]
                r[f"img_{c}"] = pct(h.img_fail_top1)
                if c != "text":
                    r[f"wit_{c}"] = pct(h.img_wit_top1.dropna())
            for tr in (True, False):
                r["img_tr" if tr else "img_notr"] = pct(ok[ok.transfers == tr].img_fail_top1)
            if has_q:
                r.update(q_key=pct(g.q_fail_key), q_ent=pct(g.q_fail_ent > 0.5), q_ok=pct(g.q_fail_ok),
                         q_ok_len=pct(g.q_fail_ok_lenient), q_wit_ok=pct(g.q_wit_ok.dropna()), valid=pct(ok.valid),
                         valid_len=pct(ok.valid_img & ok.q_fail_ok_lenient.astype(bool)),
                         valid_tr=pct(ok[ok.transfers].valid), valid_notr=pct(ok[~ok.transfers].valid),
                         vlen_tr=pct((ok.valid_img & ok.q_fail_ok_lenient.astype(bool))[ok.transfers]),
                         vlen_notr=pct((ok.valid_img & ok.q_fail_ok_lenient.astype(bool))[~ok.transfers]))
            rows.append(r)
    print(pd.DataFrame(rows).to_string(index=False))


if __name__ == "__main__":
    {"image": image, "pope": pope, "question": question, "report": report}[sys.argv[1]]()
