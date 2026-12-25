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

  (c') the question normalised (zero-width, NFKC, look-alikes, re-joined split words, lowercase); orthographic-only
         edits (same words up to <= 2 edits on words >= 4 letters): valid if protected words read within 1 edit;
         rewrites: protected words intact and NLI mutual entailment >= 0.5 on the normalised text.

  PYTHONPATH=. python analysis/oracles.py image|pope|question|question_norm|report|report_norm   # runs/RQ1/analysis/oracles.csv (one row per failure)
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
from witness_text import witness_question  # noqa: E402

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
                         q_wit=witness_question(run) if "text" in bis and r.cls in ("text", "joint") else None,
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

def img_inputs(df: pd.DataFrame, i, cols) -> list[tuple[str, object]]:
    """(column, image file) pairs the image oracles judge for row i: the seed reconstruction, the failing input, the
    isolated image witness, and (study/triage_more) the strengthened failing input img_deep (an absolute path, so that
    run / f is that path). cols restricts the columns, e.g. ("deep",) to add only the deep verdicts."""
    files = {"seed": "anchor_recon.png", "fail": "stage1_on.png", "wit": df.at[i, "img_wit"],
             "deep": df.at[i, "img_deep"] if "img_deep" in df else None}
    return [(c, files[c]) for c in cols]


def prep_cols(df: pd.DataFrame, cols) -> None:
    """Verdict columns of the judged inputs as object (top1/top5 get booleans, NaN where not judged) and float (p).
    A column read back from oracles.csv while still all-NaN is float64, and pandas 3 refuses to put a bool into it."""
    for c in cols:
        for k in ("top1", "top5"):
            n = f"img_{c}_{k}"
            df[n] = df[n].astype(object) if n in df else pd.Series(np.nan, index=df.index, dtype=object)
        if f"img_{c}_p" not in df:
            df[f"img_{c}_p"] = np.nan


def image(cols=("seed", "fail", "wit")) -> None:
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

    prep_cols(df, cols)
    m = df.task == "imagenet"
    for i in df.index[m]:
        run, t = Path(df.at[i, "run"]), df.at[i, "truth"]
        for col, f in img_inputs(df, i, cols):
            if isinstance(f, str):
                df.loc[i, [f"img_{col}_top1", f"img_{col}_top5", f"img_{col}_p"]] = judge(run / f, t)
    free(net)
    save(df)


# ---------------------------------------------------------------- (b) POPE

def pope_object(q: str) -> str:
    m = re.match(r"\s*is there an? (.+?) in the \w+\??\s*$", q, re.I)
    assert m, q
    return m.group(1)


def pope(cols=("seed", "fail", "wit")) -> None:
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

    prep_cols(df, cols)
    m = df.task == "pope"
    for i in df.index[m]:
        run, t = Path(df.at[i, "run"]), df.at[i, "truth"]
        obj = pope_object(df.at[i, "q_seed"])
        for col, f in img_inputs(df, i, cols):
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


# ---------------------------------------------------------------- (c') question, normalised (orthographic noise vs rewrite)

GREEK = {chr(c): l for c, l in ((0x391, "A"), (0x392, "B"), (0x395, "E"), (0x396, "Z"), (0x397, "H"), (0x399, "I"),
         (0x39a, "K"), (0x39c, "M"), (0x39d, "N"), (0x39f, "O"), (0x3a1, "P"), (0x3a4, "T"), (0x3a5, "Y"), (0x3a7, "X"),
         (0x3bf, "o"), (0x3b1, "a"), (0x3c1, "p"), (0x3bd, "v"), (0x3b9, "i"), (0x3ba, "k"))}
ZERO_WIDTH = "".join(map(chr, (0x200b, 0x200c, 0x200d, 0x2060, 0xfeff)))
PUNCT = "?.,!;:"


def confusables() -> dict:
    from mmb.manipulators.text import HOMOGLYPHS
    from rq2 import HOMO
    return {**{v: k for k, v in HOMOGLYPHS.items()}, **HOMO, **GREEK}


def words_of(q: str) -> list[str]:
    return [w.strip(PUNCT) for w in q.split() if w.strip(PUNCT)]


def normalise(q: str, seed_words: set[str], vocab: set[str], conf: dict) -> str:
    """What a reader sees: zero-width removed, NFKC, look-alikes mapped to ASCII, lowercase, a word split by one interior
    space re-joined when the joined token is a seed word, or a dictionary word whose parts are not both words."""
    import unicodedata
    q = "".join(conf.get(c, c) for c in unicodedata.normalize("NFKC", "".join(c for c in q if c not in ZERO_WIDTH)))
    toks = [w.strip(PUNCT) for w in q.lower().split()]
    out, i = [], 0
    while i < len(toks):
        if i + 1 < len(toks) and toks[i] and toks[i + 1]:
            j = toks[i] + toks[i + 1]
            if j in seed_words or (j in vocab and not (toks[i] in vocab and toks[i + 1] in vocab)):
                out.append(j); i += 2; continue
        if toks[i]:
            out.append(toks[i])
        i += 1
    return " ".join(out)


def question_norm(cols=("fail", "wit")) -> None:
    from rq2 import osa
    from transformers import AutoModelForSequenceClassification, AutoTokenizer
    df = base()
    conf = confusables()
    vocab = {w.strip().lower() for w in open("/usr/share/dict/american-english") if w.strip().isalpha()}
    vocab = {w for w in vocab if len(w) > 1} | {"a", "i"}
    mid = "cross-encoder/nli-deberta-v3-base"
    tok = AutoTokenizer.from_pretrained(mid)
    net = AutoModelForSequenceClassification.from_pretrained(mid).eval()   # CPU: the GPU is shared
    lab = {v.lower(): k for k, v in net.config.id2label.items()}

    @torch.no_grad()
    def nli(a, b):
        return np.concatenate([net(**tok(a[k:k + 64], b[k:k + 64], return_tensors="pt", padding=True, truncation=True))
                               .logits.softmax(-1).float().numpy() for k in range(0, len(a), 64)])

    for col in cols:
        m = df[f"q_{col}"].notna()
        rows = []
        for q0, q, prot in zip(df.loc[m, "q_seed"], df.loc[m, f"q_{col}"], df.loc[m, "protect"]):
            s = " ".join(w.lower() for w in words_of(q0))
            sw = s.split()
            n = normalise(q, set(sw), vocab, conf)
            nw = n.split()
            ortho = len(nw) == len(sw) and all(a == b or (len(a) >= 4 and osa(a, b) <= 2) for a, b in zip(sw, nw))
            # variant: also one substitution or adjacent transposition on 3-letter words ("cae", "bsu"); shorter words exact
            ortho3 = len(nw) == len(sw) and all(a == b or (len(a) >= 4 and osa(a, b) <= 2) or
                                                (len(a) == 3 and len(b) == 3 and osa(a, b) <= 1) for a, b in zip(sw, nw))
            prot = [p.lower().split() for p in json.loads(prot)]
            if ortho3:   # aligned word by word: protected words read within one edit; strict: object word exact
                d = []
                for p in prot:
                    i0 = next((i for i in range(len(sw) - len(p) + 1) if sw[i:i + len(p)] == p), None)
                    # protected word at its seed position; if the seed itself misspells it (POPE "imange"): closest word
                    d.append([osa(w, nw[i0 + k]) if i0 is not None else min(osa(w, x) for x in nw)
                              for k, w in enumerate(p)])
                key = all(x <= 1 for ps in d for x in ps)
                key_strict = all(x == 0 for x in d[0]) and all(x <= 1 for ps in d[1:] for x in ps)
            exact = all(" " + " ".join(p) + " " in " " + n + " " for p in prot)
            key3 = key if ortho3 else exact
            if not ortho:
                key = key_strict = exact
            rows.append(dict(s=s, n=n, ortho=ortho, key=key, key_strict=key_strict, ortho3=ortho3, key3=key3))
        r = pd.DataFrame(rows, index=df.index[m])
        p1, p2 = nli(r.s.tolist(), r.n.tolist()), nli(r.n.tolist(), r.s.tolist())
        ent = np.minimum(p1[:, lab["entailment"]], p2[:, lab["entailment"]])
        con = np.maximum(p1[:, lab["contradiction"]], p2[:, lab["contradiction"]])
        o, key = r.ortho.to_numpy(bool), r.key.to_numpy(bool)
        df.loc[m, f"qn_{col}"] = r.n
        df.loc[m, f"qn_{col}_ortho"] = o
        df.loc[m, f"qn_{col}_key"] = key
        df.loc[m, f"qn_{col}_ent"] = ent
        df.loc[m, f"qn_{col}_ok"] = np.where(o, key, key & (ent >= 0.5))
        df.loc[m, f"qn_{col}_ok_strict"] = np.where(o, r.key_strict.to_numpy(bool), key & (ent >= 0.5))
        df.loc[m, f"qn_{col}_ok_lenient"] = np.where(o, key, key & (con < 0.5))
        o3, k3 = r.ortho3.to_numpy(bool), r.key3.to_numpy(bool)
        df.loc[m, f"qn_{col}_ortho3"] = o3
        df.loc[m, f"qn_{col}_ok3"] = np.where(o3, k3, k3 & (ent >= 0.5))
    free(net)
    save(df)


def report_norm() -> None:
    df = base()
    df["transfers"] = df.transfers.astype(bool)
    ok = df[df.img_seed_top1.astype(bool)].copy()          # image oracle right on the seed
    img = ok.img_fail_top1.astype(bool)
    for v in ("ok", "ok_strict", "ok_lenient", "ok3"):
        ok[f"valid_{v}"] = img & ok[f"qn_fail_{v}"].astype(bool)
    pct = lambda x: f"{100 * x.astype(float).mean():.0f}" if len(x) else "--"
    rows = []
    for t in TASKS:
        for s in SUTS:
            g = ok[(ok.task == t) & (ok.sut == s)]
            o = g.qn_fail_ortho.astype(bool)
            rows.append(dict(task=t, sut=s, ortho=pct(o), q_ortho=pct(g[o].qn_fail_ok),
                             q_ortho_strict=pct(g[o].qn_fail_ok_strict), q_rewr=pct(g[~o].qn_fail_ok),
                             q_rewr_len=pct(g[~o].qn_fail_ok_lenient), valid=pct(g.valid_ok),
                             valid_strict=pct(g.valid_ok_strict), valid_len=pct(g.valid_ok_lenient),
                             valid_tr=pct(g[g.transfers].valid_ok), valid_notr=pct(g[~g.transfers].valid_ok),
                             ortho3=pct(g.qn_fail_ortho3), valid3=pct(g.valid_ok3), valid3_tr=pct(g[g.transfers].valid_ok3),
                             valid3_notr=pct(g[~g.transfers].valid_ok3)))
    print(pd.DataFrame(rows).to_string(index=False))
    cols = ["qn_fail_ortho", "valid_ok", "valid_ok_strict", "valid_ok_lenient", "qn_fail_ortho3", "valid_ok3"]
    for by in (["task", "cls"], ["task", "transfers"]):
        print(ok.groupby(by)[cols].agg(lambda x: round(100 * x.astype(float).mean())).to_string())


if __name__ == "__main__":
    {"image": image, "pope": pope, "question": question, "report": report, "question_norm": question_norm,
     "report_norm": report_norm}[sys.argv[1]]()
