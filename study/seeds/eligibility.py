"""Clean eligibility pass for the RQ1-RQ3 seed inputs (no search, scoring only).

ImageNet: the 16 entry-level categories of Geirhos et al. (16-class-ImageNet, 207 fine classes; indices in
geirhos16.json, taken from bethgelab/model-vs-human). Every candidate image is scored against all 16 category words.
POPE: every adversarial question, scored against Yes/No.
Each image is first passed through the VQGAN codec (the seed the experiment scores), then scored with every SUT.

  python study/seeds/eligibility.py candidates   # pick candidate images, write codec reconstructions
  python study/seeds/eligibility.py score        # score with each SUT (resumable)
  python study/seeds/eligibility.py report       # eligible counts (true answer top, margin >= MIN_MARGIN, all SUTs)
  python study/seeds/eligibility.py select       # study/seeds/inputs.csv: N_PER_TASK eligible inputs per task, stratified
The margin uses the summed label log-prob (the probability of generating the label); the length-normalised score
favours multi-token labels (bicycle, bottle, airplane ...) when the options differ in token count.
"""
from __future__ import annotations

import glob
import io
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image

HERE = Path(__file__).resolve().parent
OUT = Path("runs/SEEDS")
SUTS = {"qwen": "Qwen/Qwen3.5-4B", "internvl": "OpenGVLab/InternVL3_5-4B-HF",
        "ministral": "mistralai/Ministral-3-3B-Instruct-2512"}
IMAGENET = Path.home() / "data/imagenet-val-hf/data"
POPE = Path.home() / "data/pope/data"
PER_CATEGORY = 50          # candidate images per ImageNet category, spread over its fine classes
EXCLUDE_CLASSES = {13}     # junco: its images include RQ0 held-out inputs
MIN_MARGIN = 1.0
PROMPT_IMAGENET = "What is the main subject in this image?"
ANSWER_FORMAT = " Answer with exactly one of these options: {categories}."
RNG = 0
N_PER_TASK = 192           # 12 per ImageNet category (16), 96 Yes + 96 No on POPE; one item per image


def categories() -> dict[str, list[int]]:
    return json.loads((HERE / "geirhos16.json").read_text())


def candidates() -> None:
    from mmb.manipulators.image.latent import LatentImageManipulator
    rng = np.random.default_rng(RNG)
    cats = categories()
    fine = {i: c for c, idx in cats.items() for i in idx if i not in EXCLUDE_CLASSES}
    files = sorted(glob.glob(str(IMAGENET / "*.parquet")))
    labels = pd.concat([pd.read_parquet(f, columns=["label"]).assign(file=f, row=lambda d: range(len(d)))
                        for f in files], ignore_index=True)
    labels = labels[labels.label.isin(fine)].assign(category=lambda d: d.label.map(fine))
    picked = []
    for c, g in labels.groupby("category"):
        # round-robin over fine classes so a large category is not dominated by one class
        g = g.sample(frac=1, random_state=RNG).assign(k=lambda d: d.groupby("label").cumcount())
        picked.append(g.sort_values(["k", "label"]).head(PER_CATEGORY))
    inet = pd.concat(picked, ignore_index=True)
    pope = pd.concat([pd.read_parquet(f) for f in sorted(glob.glob(str(POPE / "test-*.parquet")))])
    pope = pope[pope.category == "adversarial"].reset_index(drop=True)

    man = LatentImageManipulator.from_config(device="cuda")
    rec_dir = OUT / "recon"
    rec_dir.mkdir(parents=True, exist_ok=True)
    rows = []
    for f, g in inet.groupby("file"):
        imgs = pd.read_parquet(f, columns=["image"]).image
        for r in g.itertuples():
            iid = f"imagenet_{Path(f).stem.split('-')[1]}_{r.row:05d}"
            p = rec_dir / f"{iid}.png"
            if not p.exists():
                man.prepare(Image.open(io.BytesIO(imgs.iloc[r.row]["bytes"])).convert("RGB")).reconstruction.save(p)
            rows.append(dict(task="imagenet", item=iid, image=str(p), truth=r.category, fine_class=int(r.label),
                             prompt=PROMPT_IMAGENET))
    done = {}
    for r in pope.itertuples():
        p = rec_dir / f"pope_{r.image_source}.png"
        if r.image_source not in done:
            if not p.exists():
                man.prepare(Image.open(io.BytesIO(r.image["bytes"])).convert("RGB")).reconstruction.save(p)
            done[r.image_source] = p
        rows.append(dict(task="pope", item=f"pope_{r.question_id}", image=str(p), truth=r.answer.capitalize(),
                         image_source=r.image_source, prompt=r.question))
    pd.DataFrame(rows).to_csv(OUT / "candidates.csv", index=False)
    print(pd.DataFrame(rows).groupby(["task", "truth"]).size().to_string())


def score() -> None:
    from mmb.sut.scorer import create_scorer
    cand = pd.read_csv(OUT / "candidates.csv")
    opts = {"imagenet": list(categories()), "pope": ["Yes", "No"]}
    for sut, model_id in SUTS.items():
        path = OUT / f"scores_{sut}.csv"
        if path.exists() and "logprob_sum" not in path.read_text().split("\n", 1)[0]:
            # first pass stored only the length-normalised score; Yes/No are one token, so POPE carries over
            old = pd.read_csv(path)
            old = old[old.item.str.startswith("pope_")].assign(logprob_sum=lambda d: d.logprob_norm)
            old[["item", "option", "logprob_sum", "logprob_norm"]].to_csv(path, index=False)
        have = set(pd.read_csv(path).item) if path.exists() else set()
        todo = cand[~cand.item.isin(have)]
        if todo.empty:
            continue
        sc = create_scorer(model_id, "cuda")
        with open(path, "a") as fh:
            if not have:
                fh.write("item,option,logprob_sum,logprob_norm\n")
            for i, r in enumerate(todo.itertuples()):
                o = opts[r.task]
                res = {lbl: (s, n) for lbl, s, n, _ in sc.score_categories(
                    Image.open(r.image).convert("RGB"), r.prompt + ANSWER_FORMAT.format(categories=", ".join(o)), o)}
                fh.writelines(f'{r.item},"{c}",{res[c][0]},{res[c][1]}\n' for c in o)
                if i % 50 == 0:
                    fh.flush()
                    print(sut, i, len(todo), flush=True)
        del sc
        import gc, torch
        gc.collect(); torch.cuda.empty_cache()


def report(col: str = "logprob_sum") -> pd.DataFrame:
    cand = pd.read_csv(OUT / "candidates.csv")
    per = []
    for sut in SUTS:
        s = pd.read_csv(OUT / f"scores_{sut}.csv").merge(cand[["item", "truth"]], on="item")
        true = s[s.option == s.truth].set_index("item")[col]
        other = s[s.option != s.truth]
        best = other.loc[other.groupby("item")[col].idxmax()].set_index("item")
        per.append(pd.DataFrame({f"margin_{sut}": true - best[col], f"runner_{sut}": best.option}))
    df = cand.set_index("item").join(pd.concat(per, axis=1))
    m = df.filter(like="margin_")
    df["eligible"] = m.notna().all(axis=1) & (m.min(axis=1) >= MIN_MARGIN)
    df.to_csv(OUT / "eligibility.csv")
    pope = df[df.task == "pope"]
    print("ImageNet eligible per category (of candidates):")
    print(df[df.task == "imagenet"].groupby("truth").eligible.agg(["sum", "size"]).to_string())
    print("POPE eligible questions per answer, and images with >= 1 eligible question of that answer:")
    print(pope.groupby("truth").agg(questions=("eligible", "sum"), of=("eligible", "size")).to_string())
    print(pope[pope.eligible].groupby("truth").image_source.nunique().to_string())
    for sut in SUTS:
        print(sut, "accuracy (true answer top):", round(float((df[f"margin_{sut}"] > 0).groupby(df.task).mean()
                                                            .round(3).to_dict()["imagenet"]), 3),
              float((df[f"margin_{sut}"] > 0).groupby(df.task).mean().round(3).to_dict()["pope"]))
    return df


def select() -> None:
    df = report().reset_index()
    el = df[df.eligible].sample(frac=1, random_state=RNG)
    inet = el[el.task == "imagenet"]
    k = N_PER_TASK // inet.truth.nunique()
    # round-robin over fine classes within each category
    inet = (inet.assign(r=lambda d: d.groupby(["truth", "fine_class"]).cumcount())
            .sort_values(["r", "fine_class"]).groupby("truth").head(k))
    pope = el[el.task == "pope"].drop_duplicates("image_source")
    pope = pope.groupby("truth").head(N_PER_TASK // 2)
    out = pd.concat([inet, pope])
    assert len(inet) == len(pope) == N_PER_TASK, (len(inet), len(pope))
    cols = ["task", "item", "truth", "fine_class", "image_source", "prompt", "image"]
    out[cols].sort_values(["task", "truth", "item"]).to_csv(HERE / "inputs.csv", index=False)
    print(out.groupby(["task", "truth"]).size().to_string())


if __name__ == "__main__":
    {"candidates": candidates, "score": score, "report": report, "select": select}[sys.argv[1]]()
