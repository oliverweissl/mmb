"""RQ0 operator calibration: configs per binary-search step, per-run summary, next weights (driven by RQ0.sh).

Each step runs MMBA once image-only (weight w_img) and once text-only (weight w_txt) on the same held-out inputs for
every model. Effectiveness of a run = closest approach 1 - min_k g_k / g_0 (>= 1: the answer flipped). Realism = cosine
of the input at the closest approach to the original: images by the OpenCLIP ViT-bigG/14 cosine (VLTest's filter model,
threshold 0.90), questions by chrF++ against the seed question (threshold 0.50, the lowest chrF++ that MoST's orthographic
operators reach at full severity; bigG punishes a single split word down to ~0.75 and every sentence encoder tested ranks
typos below meaning changes). A channel is realistic at a weight when its median realism is >= its threshold. Each weight
is bisected on [1, 5] (step 1 tests 1, step 2 tests 5, then the midpoint between the largest realistic and the smallest
unrealistic weight; below 1 towards W_MIN when 1 is already unrealistic). The text cosine is taken on the skeleton of the question (homoglyphs mapped back to their Latin
letters, zero-width characters removed, cf. Unicode TR39 confusables), so it charges what a reader sees: typos, split
words and rewrites, not invisible code points. After at least MIN_STEPS steps, stop when both channels are realistic and equally effective
(paired Wilcoxon p > 0.05); else after MAX_STEPS take the Pareto-best step (realism, balance).
"""
from __future__ import annotations

import argparse
import copy
import glob
import json
import os
import unicodedata
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

HERE = Path(__file__).resolve().parent
ROOT = Path(os.environ.get("RQ0_ROOT", "runs/RQ0"))
SUTS = {"qwen": "Qwen/Qwen3.5-4B", "internvl": "OpenGVLab/InternVL3_5-4B-HF",
        "ministral": "mistralai/Ministral-3-3B-Instruct-2512"}
CHANNELS = {"image": "image_only", "text": "text_only"}
W_MIN, W_LO, W_HI, COS_MIN, CHRF_MIN, ALPHA = 0.25, 1.0, 5.0, 0.90, 0.50, 0.05
REAL_MIN = {"image": COS_MIN, "text": CHRF_MIN}  # realism threshold per channel
# text-only rerun (RQ0_TEXT_ONLY=1, after a text-operator change): no image runs and no image weight; only w_txt is
# bisected on text realism, always MAX_STEPS steps; balance against the image runs of the first calibration is
# decided afterwards in RQ0.ipynb over all pairs of tested weights
TEXT_ONLY = bool(os.environ.get("RQ0_TEXT_ONLY"))
# image-only rerun (RQ0_IMAGE_ONLY=1, after an image-operator change), the mirror of TEXT_ONLY: no text runs and no text
# weight; only w_img is bisected on image realism, always MAX_STEPS steps; balance against the text runs of another
# calibration is decided afterwards over all pairs of tested weights. RQ0_IMAGE_BASIS / RQ0_IMAGE_SNAP select the image
# block (e.g. cellrand + snap to live codewords, 2026-12-02)
IMAGE_ONLY = bool(os.environ.get("RQ0_IMAGE_ONLY"))
MAX_STEPS = int(os.environ.get("RQ0_MAX_STEPS", 7))
MIN_STEPS = min(int(os.environ.get("RQ0_MIN_STEPS", 5)), MAX_STEPS)  # 1 and 5 are always tested
if TEXT_ONLY or IMAGE_ONLY:
    MIN_STEPS = MAX_STEPS
# text-only refinement (RQ0_REFINE=n): after the MAX_STEPS realism steps, n more text steps bisect w_txt in
# [W_LO, RQ0_REFINE_HI] on balance against the image-only runs at RQ0_REF_W_IMG in RQ0_REF_IMG_ROOT (paired on the
# same inputs): text more effective (median paired difference of the closest approach > 0) -> lower, else higher
REFINE = int(os.environ.get("RQ0_REFINE", 0))
REFINE_HI = float(os.environ.get("RQ0_REFINE_HI", 3.0))
CLIP = ("ViT-bigG-14", "laion2b_s39b_b160k")
BASE = {"device": "cuda", "cache_dirs": ["~/.cache/imagenet"], "generations": 30, "pop_size": 50, "seed": 0,
        "image": {"backend": "vqgan_latent", "preset": "f8-16384", "decode_batch_size": 1,
                  "latent": {"basis": "dct", "d": 16, "m_max": 0.2}},
        "text": {"d": 16, "m_max": 1.0, "batch_size": 1,  # batched SONAR decoding is batch-dependent
                 "ortho": ["fragmentation", "character_noise", "saliency"]},  # MoST orthographic genes (2026-12-01)
        "optimizer": {"algorithm": "mmba", "proximity_only": True, "mmba": {"eps": 0.001, "tau": 0.0}}}
BASE["image"]["latent"]["basis"] = os.environ.get("RQ0_IMAGE_BASIS", "dct")
BASE["image"]["latent"]["snap"] = bool(os.environ.get("RQ0_IMAGE_SNAP"))


def step_dir(k: int) -> Path:
    return ROOT / f"step{k}"


def write_configs(k: int, w_img: float, w_txt: float, generations: int | None = None,
                  pop_size: int | None = None, n_items: int | None = None) -> list[Path]:
    """One config per (model, task, channel); every config holds the task's inputs."""
    inputs = yaml.safe_load((HERE / "inputs.yaml").read_text())
    out = []
    for sut, model_id in SUTS.items():
        for task, spec in inputs.items():
            for ch, modality in CHANNELS.items():
                if (TEXT_ONLY and ch == "image") or (IMAGE_ONLY and ch == "text"):
                    continue
                c = copy.deepcopy(BASE)
                name = f"RQ0_s{k}_{task}_{sut}_{ch}"
                c.update(name=name, save_dir=str(step_dir(k) / "runs" / task / sut / ch), modality=modality,
                         categories=spec["categories"], sut={"model_id": model_id, "batched_scoring": False},
                         seeds={"mode": "slot_items", "slot_items": {"items": spec["items"][:n_items]}},
                         tags={"exp_id": "RQ0", "step": str(k), "task": task, "sut": sut, "channel": ch})
                c["image"]["latent"]["w_img"] = float(w_img)
                c["text"]["w_txt"] = float(w_txt)
                c["generations"] = generations or c["generations"]
                c["pop_size"] = pop_size or c["pop_size"]
                p = step_dir(k) / "configs" / f"{sut}__{task}__{ch}.yaml"
                p.parent.mkdir(parents=True, exist_ok=True)
                p.write_text(yaml.safe_dump(c, sort_keys=False, allow_unicode=True))
                out.append(p)
    (step_dir(k) / "weights.json").write_text(json.dumps({"step": k, "w_img": None if TEXT_ONLY else w_img, "w_txt": None if IMAGE_ONLY else w_txt}))
    return out


def skeleton(text: str) -> str:
    """What a reader sees: homoglyphs of the text manipulator back to Latin, zero-width characters dropped (TR39-style)."""
    from mmb.manipulators.text import HOMOGLYPHS, ZERO_WIDTH
    inv = {v: k for k, v in HOMOGLYPHS.items()}
    return "".join(inv.get(c, c) for c in unicodedata.normalize("NFKC", text) if c not in ZERO_WIDTH)


def chrf(text: str, ref: str) -> float:
    """chrF++ (character n-grams + word bigrams, sacrebleu defaults) of a question against the seed question, in [0, 1]."""
    from sacrebleu.metrics import CHRF
    return CHRF(word_order=2).sentence_score(text, [ref]).score / 100


def closest_approach(run: Path) -> dict:
    """Effectiveness of one run and its closest-approach input (genotype, question)."""
    s = json.loads((run / "stats.json").read_text())
    t = pd.read_parquet(run / "trace.parquet")
    a, b = s["target_classes"]
    lp = np.stack(t["logprobs"].to_numpy())
    g = (lp[:, a] - lp[:, b]) * np.sign(s["anchor_g"])
    i = int(np.argmin(g))
    return {"stats": s, "g0": abs(s["anchor_g"]), "g_min": float(g[i]), "closest": 1.0 - float(g[i]) / abs(s["anchor_g"]),
            "crossed": bool((g < 0).any()), "genotype": np.asarray(t["genotype"].iloc[i], float),
            "text": t["decoded_text"].iloc[i], "evals": len(t)}


class Realism:
    """OpenCLIP ViT-bigG/14 cosine (VLTest's filter model) for images and texts."""

    def __init__(self, device: str = "cuda") -> None:
        import open_clip
        import torch
        self.torch, self.device = torch, device
        self.model, _, self.pre = open_clip.create_model_and_transforms(*CLIP, device=device, precision="fp16")
        self.tok = open_clip.get_tokenizer(CLIP[0])
        self.model.eval()

    def _cos(self, a, b) -> float:
        a, b = a / a.norm(dim=-1, keepdim=True), b / b.norm(dim=-1, keepdim=True)
        return float((a * b).sum())

    def image(self, x, y) -> float:
        with self.torch.no_grad():
            f = self.model.encode_image(self.torch.stack([self.pre(x), self.pre(y)]).to(self.device).half())
        return self._cos(f[0], f[1])

    def text(self, x: str, y: str) -> float:
        with self.torch.no_grad():
            f = self.model.encode_text(self.tok([x, y]).to(self.device))
        return self._cos(f[0], f[1])


def summarise(k: int) -> pd.DataFrame:
    """runs.csv of step k: one row per (task, model, channel, input)."""
    from PIL import Image
    from mmb.manipulators.image.config import ImageConfig
    from mmb.manipulators.image.latent import LatentImageConfig, LatentImageManipulator
    w = json.loads((step_dir(k) / "weights.json").read_text())
    real = Realism()
    lat = {k: v for k, v in BASE["image"]["latent"].items() if k in ("basis", "d", "m_max", "snap")}
    img = None if TEXT_ONLY else LatentImageManipulator.from_config("cuda", ImageConfig(latent=LatentImageConfig(w_img=w["w_img"], **lat)))
    rows = []
    for st in sorted(glob.glob(str(step_dir(k) / "runs" / "*" / "*" / "*" / "*" / "stats.json"))):
        run = Path(st).parent
        task, sut, ch = run.parts[-4:-1]
        if (TEXT_ONLY and ch == "image") or (IMAGE_ONLY and ch == "text"):
            continue
        r = closest_approach(run)
        s = r["stats"]
        item = s["config_snapshot"]["seeds"]["slot_items"]["items"][s["seed_idx"]]
        if ch == "image":
            ctx = img.prepare(Image.open(Path(item["image"]).expanduser()))
            cos = real.image(ctx.reconstruction, img.apply(ctx, r["genotype"][slice(*s["image_slice"])]))
            rl = cos
        else:
            seed_q = item.get("prompt") or s["prompt_template"]
            cos = real.text(seed_q, skeleton(r["text"]))  # reported only
            rl = chrf(skeleton(r["text"]), seed_q)
        rows.append(dict(step=k, task=task, sut=sut, channel=ch, weight=w["w_img" if ch == "image" else "w_txt"], input=s["seed_idx"],
                         crossed=r["crossed"], closest=r["closest"], g0=r["g0"], g_min=r["g_min"], cos=cos, real=rl,
                         text=r["text"], evals=r["evals"], run=str(run)))
    df = pd.DataFrame(rows)
    df.to_csv(step_dir(k) / "runs.csv", index=False)
    return df


def step_row(df: pd.DataFrame) -> dict:
    """Balance and realism of one step (paired by task, model and input)."""
    from scipy.stats import wilcoxon
    if IMAGE_ONLY or "text" not in set(df.channel):
        g = df[df.channel == "image"]
        return {"step": int(df.step.iloc[0]), "w_img": float(g.weight.iloc[0]), "image_cr": float(g.crossed.mean()),
                "image_closest_med": float(g.closest.median()), "image_cos_med": float(g.cos.median()),
                "image_real_med": float(g.real.median()), "realistic": bool(g.real.median() >= REAL_MIN["image"])}
    if TEXT_ONLY or "image" not in set(df.channel):
        g = df[df.channel == "text"]
        return {"step": int(df.step.iloc[0]), "w_txt": float(g.weight.iloc[0]), "text_cr": float(g.crossed.mean()),
                "text_closest_med": float(g.closest.median()), "text_cos_med": float(g.cos.median()),
                "text_real_med": float(g.real.median()), "realistic": bool(g.real.median() >= REAL_MIN["text"])}
    p = df.pivot_table(index=["task", "sut", "input"], columns="channel", values="closest")
    d = (p["image"] - p["text"]).dropna()
    pw = 1.0 if (d == 0).all() else float(wilcoxon(p.loc[d.index, "image"], p.loc[d.index, "text"]).pvalue)
    out = {"step": int(df.step.iloc[0]), "pairs": len(d), "p_wilcoxon": pw}
    for ch, g in df.groupby("channel"):
        out.update({("w_img" if ch == "image" else "w_txt"): float(g.weight.iloc[0]), f"{ch}_cr": float(g.crossed.mean()),
                    f"{ch}_closest_med": float(g.closest.median()), f"{ch}_cos_med": float(g.cos.median()),
                    f"{ch}_real_med": float(g.real.median())})
    out["realistic"] = all(out[f"{ch}_real_med"] >= REAL_MIN[ch] for ch in ("image", "text"))
    out["balanced"] = bool(pw > ALPHA)
    return out


def bisect(tested: dict[float, bool]) -> float | None:
    """Next weight from {weight: realistic}: None when the interval is closed (nothing new to test)."""
    if W_LO not in tested:
        return W_LO
    if W_HI not in tested:
        return W_HI
    ok = [x for x, r in tested.items() if r]
    lo = max(ok) if ok else W_MIN  # W_MIN is not tested: assumed realistic
    bad = [x for x, r in tested.items() if not r and x > lo]
    if not bad:  # 5 still realistic: the bound is the answer
        return None
    return (lo + min(bad)) / 2


def next_step() -> dict:
    """Append every summarised step to steps.csv and decide: next weights, or the adopted ones."""
    files = sorted(glob.glob(str(ROOT / "step*" / "runs.csv")), key=lambda f: int(Path(f).parent.name[4:]))
    steps = [step_row(pd.read_csv(f)) for f in files]
    if not steps:
        return {"done": False, "step": 1, "w_img": float("nan") if TEXT_ONLY else W_LO, "w_txt": float("nan") if IMAGE_ONLY else W_LO}
    S = pd.DataFrame(steps)
    S.to_csv(ROOT / "steps.csv", index=False)
    last = steps[-1]
    if IMAGE_ONLY:
        if len(steps) >= MAX_STEPS:
            return {"done": True, "reason": f"{MAX_STEPS} image steps; weights selected over pairs", "w_img": float("nan"),
                    "w_txt": float("nan")}
        ni = bisect({r["w_img"]: r["realistic"] for r in steps})
        return {"done": False, "step": len(steps) + 1, "w_img": ni if ni is not None else last["w_img"], "w_txt": float("nan")}
    if TEXT_ONLY:
        if len(steps) >= MAX_STEPS and len(steps) < MAX_STEPS + REFINE:
            return {"done": False, "step": len(steps) + 1, "w_img": float("nan"), "w_txt": refine(steps[MAX_STEPS:])}
        if len(steps) >= MAX_STEPS:
            return {"done": True, "reason": f"{MAX_STEPS}+{REFINE} text steps; weights selected in RQ0.ipynb", "w_img": float("nan"),
                    "w_txt": float("nan")}
        nt = bisect({r["w_txt"]: r["realistic"] for r in steps})
        return {"done": False, "step": len(steps) + 1, "w_img": float("nan"), "w_txt": nt if nt is not None else last["w_txt"]}
    if len(steps) >= MIN_STEPS and last["realistic"] and last["balanced"]:
        return {"done": True, "reason": "realistic and balanced", **_pick(last)}
    nxt = {ch: bisect({r[f"w_{ch}"]: r[f"{c}_real_med"] >= REAL_MIN[c] for r in steps})
           for ch, c in (("img", "image"), ("txt", "text"))}
    if len(steps) >= MAX_STEPS or (len(steps) >= MIN_STEPS and all(v is None for v in nxt.values())):
        return {"done": True, "reason": "pareto", **_pick(_pareto(S))}
    return {"done": False, "step": len(steps) + 1,
            **{f"w_{ch}": (v if v is not None else last[f"w_{ch}"]) for ch, v in nxt.items()}}


def refine(done: list[dict]) -> float:
    """Next w_txt of the balance refinement, from the refinement steps already done (see REFINE)."""
    ref = Path(os.environ["RQ0_REF_IMG_ROOT"])
    w_img = float(os.environ["RQ0_REF_W_IMG"])
    im = pd.concat([pd.read_csv(f) for f in ref.glob("step*/runs.csv")])
    im = im[(im.channel == "image") & (im.weight == w_img)].drop_duplicates(["task", "sut", "input"]).set_index(["task", "sut", "input"]).closest
    lo, hi = W_LO, REFINE_HI
    for r in done:
        tx = pd.read_csv(step_dir(int(r["step"])) / "runs.csv").set_index(["task", "sut", "input"]).closest
        j = tx.index.intersection(im.index)
        if (tx[j] - im[j]).median() > 0:  # text more effective: lower w_txt
            hi = r["w_txt"]
        else:
            lo = r["w_txt"]
    return (lo + hi) / 2


def _pareto(S: pd.DataFrame) -> dict:
    """Pareto front over steps on (min channel realism, balance p); the most balanced realistic step, else the most
    realistic one."""
    S = S.assign(real=pd.concat([S[f"{c}_real_med"] - REAL_MIN[c] for c in ("image", "text")], axis=1).min(axis=1))  # margin
    front = S[[not ((S.real >= r.real) & (S.p_wilcoxon >= r.p_wilcoxon) & ((S.real > r.real) | (S.p_wilcoxon > r.p_wilcoxon))).any()
               for r in S.itertuples()]]
    ok = front[front.real >= 0]
    return (ok.sort_values("p_wilcoxon").iloc[-1] if len(ok) else front.sort_values("real").iloc[-1]).to_dict()


def _pick(r: dict) -> dict:
    return {"adopted_step": int(r["step"]), "w_img": float(r["w_img"]), "w_txt": float(r["w_txt"])}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    c = sub.add_parser("configs"); c.add_argument("step", type=int); c.add_argument("w_img", type=float)
    c.add_argument("w_txt", type=float); c.add_argument("--generations", type=int); c.add_argument("--pop-size", type=int)
    c.add_argument("--n-items", type=int)
    sub.add_parser("summarise").add_argument("step", type=int)
    sub.add_parser("next")
    a = ap.parse_args()
    if a.cmd == "configs":
        print("\n".join(map(str, write_configs(a.step, a.w_img, a.w_txt, a.generations, a.pop_size, a.n_items))))
    elif a.cmd == "summarise":
        print(summarise(a.step).groupby(["channel"])[["crossed", "closest", "cos", "real"]].median())
    else:
        d = next_step()
        (ROOT / "decision.json").write_text(json.dumps(d, indent=1))
        print(int(d["done"]), d.get("step", 0), d["w_img"], d["w_txt"])


if __name__ == "__main__":
    main()
