#!/usr/bin/env python
"""Prototype (2026-11-29): continuous "code interpolation" image block on the VQGAN f8-16384 latent.

Continuous version of VLTest's codebook substitution (top-kappa frequent codes -> rank-r neighbour). Per seed take the
16 most frequent code indices k of z0 (ties: lower index); gene c_j in [-1, 1] moves EVERY cell holding code k_j by
    w_img * m_max * ||e_k|| * c_j * dir,   dir = u_k = (e_tgt - e_k) / ||e_tgt - e_k||  for c_j >= 0,
                                           dir = -u_k ("neg")  or  u2_k ("second") for c_j < 0,
decoded without re-quantisation. Targets: rank-64 / rank-1024 / rank-K/2 nearest codeword (rank 0 = itself).
u2_k = the codeword in the rank window [r, 2r) (capped at K-1) whose direction is most anti-aligned with u_k.
Variant M: 8 DCT genes (dct basis d = 8, same formula as the current block) + 8 code genes on the top-8 codes.
Baseline "dct": the current block (dct, d = 16).

    ../.venv/bin/python scripts/analysis/content_block_proto.py render --cache <dir>     # GPU decode (batch 1) + LPIPS
    ../.venv/bin/python scripts/analysis/content_block_proto.py clip --cache <dir>       # CPU OpenCLIP ViT-bigG/14
    ../.venv/bin/python scripts/analysis/content_block_proto.py report --cache <dir> --out docs/figs/calib/content_block
"""
import argparse, json, sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from PIL import Image



def seed_images() -> list[tuple[str, Path]]:
    """The 16 held-out calibration seed images (cells/{imagenet,pope}_calib*.yaml), unique, in file order."""
    import yaml
    out = []
    for task in ("imagenet", "pope"):
        seen = []
        for f in sorted(Path("cells").glob(f"{task}_calib*.yaml")):
            for it in yaml.safe_load(f.read_text())["seeds"]["slot_items"]["items"]:
                p = Path(it["image"]).expanduser()
                if p not in seen:
                    seen.append(p)
        out += [(task, p) for p in seen]
    return out

M_MAX = 0.2
W_CODE = (0.5, 1.0, 2.0, 3.0)
W_DCT = (1.0, 2.0, 3.0, 4.0)
# target rank: (rank, live_only). 94.6 % of the f8-16384 codebook is dead (norm ~1e-4, all at the origin), so raw
# ranks >= ~900 land on the origin (direction -e_k). L* rank over the live codes only (norm > 1e-2); LK2 = n_live // 2.
RANKS = {"r64": (64, False), "r1024": (1024, False), "rK2": (8192, False),
         "L64": (64, True), "L256": (256, True), "LK2": (None, True)}
NAMES = [f"g{i + 1}" for i in range(6)] + ["+1", "-1"]
CLIP_REPO = "laion/CLIP-ViT-bigG-14-laion2B-39B-b160k"
CLIP_REPO_H = "laion/CLIP-ViT-H-14-laion2B-s32B-b79K"
# per-process GPU cap (fp16 vision tower + activations); bigG needs ~4.6 GiB, H ~2 GiB
CLIP_GPU_GIB = {CLIP_REPO: 4.6 * 2**30, CLIP_REPO_H: 2.0 * 2**30}


def genotypes(d: int = 16) -> np.ndarray:
    rng = np.random.default_rng(0)
    return np.vstack([rng.uniform(-1, 1, (6, d)), np.ones(d), -np.ones(d)])


def variants() -> list[str]:
    """code_*: top-16 frequent codes (one gene each, as specified); cl_*: 16 code clusters covering every cell
    (e-means, arXiv 2611.09501, over the codes of all cells); M_* / Mcl_*: 8 dct genes + 8 code genes."""
    raw = ("r64", "r1024", "rK2")
    live = ("L64", "L256", "LK2")
    v = [f"code_{t}_{n}" for t in raw for n in ("neg", "second")] + [f"M_{t}_neg" for t in raw]
    v += [f"cl_{t}_{n}" for t in live for n in ("neg", "second")] + [f"Mcl_{t}_neg" for t in live]
    return v + ["dct"]


def emeans_groups(E: torch.Tensor, idx: torch.Tensor, k: int, seed: int = 0) -> list[list[int]]:
    """Partition the image's codes into k gene groups with e-means (faiss.contrib.e_means.NumpyEmeans, faiss-cpu 1.16.0,
    arXiv 2611.09501; library defaults, seed fixed) over the codebook vectors of all h*w cells, so a code counts once per
    cell holding it. Labels from em.assign (exact nearest final centroid), so all cells of one code share one group.
    Gene 0 = largest group."""
    from faiss.contrib.e_means import NumpyEmeans
    cells = idx.reshape(-1).cpu().numpy()
    X = np.ascontiguousarray(E.float().cpu().numpy()[cells])
    em = NumpyEmeans(X.shape[1], k, seed=seed)
    em.train(X)
    _, lab = em.assign(X)
    lab = np.asarray(lab).reshape(-1)
    share = np.bincount(lab, minlength=k)
    order = sorted(range(k), key=lambda j: -share[j])
    return [sorted({int(c) for c in np.unique(cells[lab == j])}) for j in order]


class CodeBlock:
    """Codebook neighbour ranks on the CPU, per code on demand (a full K x K matrix does not fit next to the queue)."""

    def __init__(self, E: torch.Tensor):
        self.device = E.device
        self.E = E.detach().double().cpu()                    # (K, 4) codebook
        self.live = torch.where(self.E.norm(dim=1) > 1e-2)[0]
        self._rows: dict[int, tuple[torch.Tensor, torch.Tensor]] = {}
        self._dirs: dict[tuple[int, int], tuple[torch.Tensor, torch.Tensor]] = {}

    def rank(self, t: str) -> int:
        r, live = RANKS[t]
        return len(self.live) // 2 if r is None else r

    def row(self, k: int, live: bool) -> tuple[torch.Tensor, torch.Tensor]:
        if (k, live) not in self._rows:
            d = (self.E - self.E[k]).norm(dim=1)
            o = torch.argsort(d, stable=True)                    # rank 0 = itself
            if live:
                o = o[torch.isin(o, self.live)]
            self._rows[(k, live)] = (d, o)
        return self._rows[(k, live)]

    def rank_dist(self, k: int, t: str) -> float:
        d, o = self.row(k, RANKS[t][1])
        return float(d[o[self.rank(t)]])

    def dirs(self, k: int, t: str) -> tuple[torch.Tensor, torch.Tensor]:
        r = self.rank(t)
        if (k, t) not in self._dirs:
            _, o = self.row(k, RANKS[t][1])
            e = self.E[k]
            u = self.E[o[r]] - e
            u = u / u.norm()
            win = o[r:min(2 * r, len(self.E))]
            v = self.E[win] - e
            v = v / v.norm(dim=1, keepdim=True)
            u2 = v[(v @ u).argmin()]
            self._dirs[(k, t)] = (u.float().to(self.device), u2.float().to(self.device))
        return self._dirs[(k, t)]


def code_fields(cb: CodeBlock, idx: torch.Tensor, groups: list[list[int]], t: str):
    """Per-cell fields for one (image, grouping, target): gene index (-1 = no gene), ||e_k||, u_k, u2_k."""
    h, wd = idx.shape
    gene = torch.full((h, wd), -1, dtype=torch.long, device=idx.device)
    norm = torch.zeros(h, wd, device=idx.device)
    U = torch.zeros(4, h, wd, device=idx.device); U2 = torch.zeros_like(U)
    for j, grp in enumerate(groups):
        for k in grp:
            m = idx == k
            if not m.any():
                continue
            u, u2 = cb.dirs(k, t)
            gene[m] = j; norm[m] = float(cb.E[k].norm()); U[:, m] = u[:, None]; U2[:, m] = u2[:, None]
    return gene, norm, U, U2


def code_delta(fields, c: np.ndarray, mode: str, w: float) -> torch.Tensor:
    """(4, h, w) displacement: every cell of gene j moves by w m_max ||e_k|| |c_j| along u_k (c_j >= 0) or
    -u_k / u2_k (c_j < 0), each code along its own direction."""
    gene, norm, U, U2 = fields
    cc = torch.as_tensor(np.append(np.asarray(c, dtype=np.float32), 0.0), device=gene.device)[gene]   # -1 -> 0
    neg = (cc < 0)[None]
    D = torch.where(neg, -U if mode == "neg" else U2, U)
    return w * M_MAX * norm[None] * cc.abs()[None] * D


def render(a) -> None:
    from mmb.manipulator.image.latent import LatentImageConfig, LatentImageManipulator
    from mmb.manipulator.image.latent_bases import build_basis
    from mmb.manipulator.image.loading import load_vqgan
    from mmb.validity.proxies import ProxyModels
    model = load_vqgan("f8-16384")
    man = LatentImageManipulator(model, LatentImageConfig(basis="dct", d=16, m_max=M_MAX), device=a.device,
                                 decode_batch_size=1)
    E = man._model.quantize.embedding.weight.detach().float()
    cb = CodeBlock(E)
    B8 = torch.from_numpy(build_basis("dct", 8)).to(E.device).reshape(8, -1)
    lp = ProxyModels(local_files_only=True)
    G = genotypes()
    prev = pd.read_csv(a.cache / "render.csv") if (a.cache / "render.csv").exists() else pd.DataFrame(
        columns=["image", "variant"])
    done = prev.groupby("image").variant.agg(set).to_dict()
    rows = prev.to_dict("records")
    meta = json.loads((a.cache / "meta.json").read_text()) if (a.cache / "meta.json").exists() else {}
    for task, path in seed_images():
        stem = f"{task}_{path.stem}"
        (a.cache / stem).mkdir(parents=True, exist_ok=True)
        ctx = man.prepare(Image.open(path))
        z0 = ctx.z0
        idx = torch.stack([torch.cdist(zz[None], E)[0].argmin(1) for zz in z0.permute(1, 2, 0).reshape(-1, 4).split(256)]
                    ).reshape(z0.shape[1:]) if False else torch.cat([torch.cdist(zz, E).argmin(1) for zz in
                    z0.permute(1, 2, 0).reshape(-1, 4).split(256)]).reshape(z0.shape[1:])
        vals, cnt = torch.unique(idx, return_counts=True)
        top = [int(vals[i]) for i in sorted(range(len(vals)), key=lambda i: (-int(cnt[i]), int(vals[i])))[:16]]
        cover16 = float(sum(int((idx == k).sum()) for k in top) / idx.numel())
        cover8 = float(sum(int((idx == k).sum()) for k in top[:8]) / idx.numel())
        meta[stem] = dict(n_unique=int(len(vals)), cover16=cover16, cover8=cover8,
                          n_live=int(len(cb.live)),
                          rel_dist={t: float(np.median([cb.rank_dist(k, t) / float(E[k].norm()) for k in top]))
                                    for t in RANKS})
        g16, g8 = emeans_groups(E, idx, 16), emeans_groups(E, idx, 8)
        meta[stem]["cluster16_cover_max"] = max(float(sum(int((idx == k).sum()) for k in g) / idx.numel()) for g in g16)
        ctx.reconstruction.save(a.cache / stem / "recon.png")
        man.preprocess(Image.open(path)).save(a.cache / stem / "orig.png")
        _fc = {}

        def fld(kind, t):
            if (kind, t) not in _fc:
                grp = {"code": [[k] for k in top], "cl": g16, "M": [[k] for k in top[:8]], "Mcl": g8}[kind]
                _fc[(kind, t)] = code_fields(cb, idx, grp, t)
            return _fc[(kind, t)]

        for v in variants():
            if v in done.get(stem, set()):
                continue
            ws = W_DCT if v == "dct" else W_CODE
            for w in ws:
                for nm, c in zip(NAMES, G):
                    if v == "dct":
                        man.w_img = w
                        z = man.latents(ctx, c[None])[0]
                    elif v.startswith(("code_", "cl_")):
                        kind, t, mode = v.split("_")
                        z = z0 + code_delta(fld(kind, t), c, mode, w)
                    else:
                        kind, t, mode = v.split("_")
                        cd = torch.as_tensor(c[:8], dtype=torch.float32, device=E.device)
                        dd = (cd[None] @ B8)[0].reshape(z0.shape)
                        z = z0 + w * M_MAX * ctx.z0_norm / np.sqrt(8) * dd + code_delta(fld(kind, t), c[8:], mode, w)
                    rel = float((z - z0).norm() / ctx.z0_norm)
                    im = man._decode(z[None])[0]
                    fn = f"{v}__w{w:g}__{nm}.png"
                    im.save(a.cache / stem / fn)
                    rows.append(dict(image=stem, task=task, variant=v, w_img=w, genotype=nm, rel_latent=rel,
                                     lpips=float(lp.lpips(ctx.reconstruction, im)), file=f"{stem}/{fn}"))
        print(stem, json.dumps(meta[stem]), flush=True)
        pd.DataFrame(rows).to_csv(a.cache / "render.csv", index=False)
        (a.cache / "meta.json").write_text(json.dumps(meta, indent=1))


def load_clip(repo: str, dev: torch.device, extra_gib: float = 0.0):
    """OpenCLIP vision tower (transformers format) -> (model, embed(list[PIL]) -> L2-normalised (n, D) on CPU).
    On cuda: fp16, refuses to start without headroom and caps this process (the GPU is shared with the run queue);
    extra_gib reserves room for other models in the same process (e.g. the VQGAN)."""
    from huggingface_hub import snapshot_download
    from safetensors.torch import load_file
    from transformers import CLIPConfig, CLIPImageProcessor, CLIPVisionModelWithProjection
    if dev.type == "cuda":
        if dev.index is None:
            dev = torch.device("cuda", torch.cuda.current_device())
        free, total = torch.cuda.mem_get_info(dev)
        cap = CLIP_GPU_GIB[repo] + extra_gib * 2**30
        if free < cap + 0.5 * 2**30:
            raise SystemExit(f"only {free / 2**30:.1f} GiB free on {dev}; not starting CLIP next to the queue")
        torch.cuda.set_per_process_memory_fraction(cap / total, dev)
    p = Path(snapshot_download(repo, allow_patterns=["config.json", "preprocessor_config.json", "model.safetensors",
                                                     "pytorch_model-0000*-of-00002.safetensors"]))
    m = CLIPVisionModelWithProjection(CLIPConfig.from_pretrained(p).vision_config).eval()
    sd = {}
    for f in sorted(p.glob("pytorch_model-*.safetensors")) + sorted(p.glob("model.safetensors")):
        sd.update({k: v for k, v in load_file(f).items() if k.startswith(("vision_model.", "visual_projection."))})
    missing, _ = m.load_state_dict(sd, strict=False)
    assert not [k for k in missing if "position_ids" not in k], missing
    del sd
    if dev.type == "cuda":
        m = m.half().to(dev)
    proc = CLIPImageProcessor.from_pretrained(p)

    @torch.no_grad()
    def embed(images, batch: int = 8):
        out = []
        for s in range(0, len(images), batch):
            x = proc(images=[im.convert("RGB") for im in images[s:s + batch]], return_tensors="pt")["pixel_values"]
            e = m(pixel_values=x.to(dev, dtype=next(m.parameters()).dtype)).image_embeds.float()
            out.append(torch.nn.functional.normalize(e, dim=-1).cpu())
        return torch.cat(out)

    return m, embed


def clip(a) -> None:
    from huggingface_hub import snapshot_download
    from safetensors.torch import load_file
    from transformers import CLIPConfig, CLIPImageProcessor, CLIPVisionModelWithProjection
    torch.set_num_threads(a.threads)
    dev = torch.device(a.clip_device)
    if dev.type == "cuda" and dev.index is None:
        dev = torch.device("cuda", torch.cuda.current_device())
    if dev.type == "cuda":
        # shares the GPU with the run queue: refuse to start without headroom, and cap this process so that an
        # overrun fails here rather than in the queue
        free, total = torch.cuda.mem_get_info(dev)
        cap = CLIP_GPU_GIB[a.clip_repo]
        if free < cap + 0.5 * 2**30:
            raise SystemExit(f"only {free / 2**30:.1f} GiB free on {dev}; not starting CLIP next to the queue")
        torch.cuda.set_per_process_memory_fraction(cap / total, dev)
    p = Path(snapshot_download(a.clip_repo, allow_patterns=["config.json", "preprocessor_config.json",
                                                            "model.safetensors", "pytorch_model-0000*-of-00002.safetensors"]))
    cfg = CLIPConfig.from_pretrained(p)
    m = CLIPVisionModelWithProjection(cfg.vision_config).eval()
    sd = {}
    for f in sorted(p.glob("pytorch_model-*.safetensors")) + sorted(p.glob("model.safetensors")):
        sd.update({k: v for k, v in load_file(f).items() if k.startswith(("vision_model.", "visual_projection."))})
    missing, unexpected = m.load_state_dict(sd, strict=False)
    assert not [k for k in missing if "position_ids" not in k], missing
    del sd
    if dev.type == "cuda":
        m = m.half().to(dev)
    proc = CLIPImageProcessor.from_pretrained(p)
    df = pd.read_csv(a.cache / "render.csv")
    out = a.cache / a.clip_out
    done = set(pd.read_csv(out).file) if out.exists() else set()
    emb_rec = {}

    @torch.no_grad()
    def embed(paths):
        x = proc(images=[Image.open(a.cache / q).convert("RGB") for q in paths], return_tensors="pt")["pixel_values"]
        x = x.to(dev, dtype=next(m.parameters()).dtype)
        e = m(pixel_values=x).image_embeds.float()
        return torch.nn.functional.normalize(e, dim=-1).cpu()

    todo = df[~df.file.isin(done) & (df.variant.isin(a.variants) if a.variants else True)]
    with open(out, "a") as fh:
        if not done:
            fh.write("file,clip_sim\n")
        for stem, g in todo.groupby("image", sort=False):
            emb_rec[stem] = embed([f"{stem}/recon.png"])[0]
            files = g.file.tolist()
            for s in range(0, len(files), a.batch):
                e = embed(files[s:s + a.batch])
                for f, v in zip(files[s:s + a.batch], (e @ emb_rec[stem]).tolist()):
                    fh.write(f"{f},{v:.5f}\n")
                fh.flush()
            print(stem, "clip done", flush=True)


def _hp_gray(im: Image.Image) -> Image.Image:
    """Colour- and lighting-invariant view: greyscale, minus a Gaussian blur (sigma 8 px), unit std, as RGB."""
    from PIL import ImageFilter
    L = im.convert("L")
    g = np.asarray(L, dtype=np.float32)
    lo = np.asarray(L.filter(ImageFilter.GaussianBlur(8)), dtype=np.float32)
    h = g - lo
    h = h / (h.std() + 1e-6)
    h = np.clip(128 + 40 * h, 0, 255).astype(np.uint8)
    return Image.fromarray(h).convert("RGB")


def struct(a) -> None:
    """texture LPIPS = LPIPS(hp_gray(recon), hp_gray(render)): structure / texture change, blind to colour and
    low-frequency lighting. Written to struct.csv (file, tex_lpips), resumable."""
    from mmb.validity.proxies import ProxyModels
    lp = ProxyModels(local_files_only=True)
    df = pd.read_csv(a.cache / "render.csv")
    out = a.cache / "struct.csv"
    done = set(pd.read_csv(out).file) if out.exists() else set()
    with open(out, "a") as fh:
        if not done:
            fh.write("file,tex_lpips\n")
        for stem, g in df[~df.file.isin(done)].groupby("image", sort=False):
            ref = _hp_gray(Image.open(a.cache / stem / "recon.png"))
            for f in g.file:
                if not (a.cache / f).exists():
                    continue
                fh.write(f"{f},{float(lp.lpips(ref, _hp_gray(Image.open(a.cache / f)))):.5f}\n")
            fh.flush()
            print(stem, "struct done", flush=True)


def report(a) -> None:
    import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
    a.out.mkdir(parents=True, exist_ok=True)
    df = pd.read_csv(a.cache / "render.csv")
    if (a.cache / a.clip_out).exists():
        df = df.merge(pd.read_csv(a.cache / a.clip_out).drop_duplicates("file"), on="file", how="left")
    else:
        df["clip_sim"] = np.nan
    if (a.cache / "struct.csv").exists():
        df = df.merge(pd.read_csv(a.cache / "struct.csv").drop_duplicates("file"), on="file", how="left")
    else:
        df["tex_lpips"] = np.nan
    df["tex_share"] = df.tex_lpips / df.lpips
    meta = json.loads((a.cache / "meta.json").read_text())
    df.drop(columns=["file"]).to_csv(a.out / "metrics.csv", index=False)
    agg = df.groupby(["variant", "w_img"]).agg(n=("lpips", "size"), lpips_med=("lpips", "median"),
                                              lpips_max=("lpips", "max"), tex_med=("tex_lpips", "median"),
                                              tex_share=("tex_share", "median"), rel_latent_med=("rel_latent", "median"),
                                              clip_med=("clip_sim", "median"), clip_min=("clip_sim", "min"),
                                              share_ge_090=("clip_sim", lambda s: float((s.dropna() >= 0.90).mean()) if s.notna().any() else float("nan")),
                                              n_clip=("clip_sim", "count")
                                              ).reset_index()
    L = [f"# Content block prototype: LPIPS / CLIP ({a.clip_out}) vs codec reconstruction", "",
         "tex LPIPS = LPIPS on high-pass normalised greyscale (blind to colour / lighting); tex share = tex LPIPS / LPIPS "
         "(median per render): higher = more of the change is structure / texture.", "",
         "| variant | w_img | n | median rel. latent | median LPIPS | max LPIPS | median tex LPIPS | tex share | median CLIP | min CLIP | share CLIP >= 0.90 |",
         "|---|---|---|---|---|---|---|---|---|---|---|"]
    for r in agg.itertuples():
        L.append(f"| {r.variant} | {r.w_img:g} | {r.n} | {r.rel_latent_med:.3f} | {r.lpips_med:.3f} | {r.lpips_max:.3f} | "
                 f"{r.tex_med:.3f} | {r.tex_share:.2f} | {r.clip_med:.3f} | {r.clip_min:.3f} | {r.share_ge_090:.0%} (n={r.n_clip}) |")
    L += ["", "Cap (largest w_img with >= 95 % of renders at CLIP >= 0.90):", ""]
    for v, g in agg.groupby("variant"):
        ok = g[g.share_ge_090 >= 0.95].w_img
        L.append(f"- {v}: " + ("not CLIP-scored" if g.n_clip.sum() == 0 else (f"{ok.max():g}" if len(ok) else "none")))
    L += ["", "Per image: unique codes, share of cells held by the top-16 / top-8 codes, largest of the 16 clusters, "
          "median ||e_tgt - e_k|| / ||e_k|| over the top-16 codes:", "",
          "| image | unique | top-16 cover | top-8 cover | max cluster | " + " | ".join(RANKS) + " |",
          "|---|---|---|---|---|" + "---|" * len(RANKS)]
    for s, m in meta.items():
        L.append(f"| {s} | {m['n_unique']} | {m['cover16']:.0%} | {m['cover8']:.0%} | {m.get('cluster16_cover_max', float('nan')):.0%} | "
                 + " | ".join(f"{m['rel_dist'].get(t, float('nan')):.2f}" for t in RANKS) + " |")
    (a.out / "summary.md").write_text("\n".join(L) + "\n")
    print("\n".join(L))

    def cell(ax, f, title):
        ax.imshow(Image.open(a.cache / f)); ax.set_xticks([]); ax.set_yticks([]); ax.set_title(title, fontsize=6)

    key = df.set_index("file")
    # comparison sheets: rows = variants, columns = recon | g1 at each w | -1 at each w
    for stem in a.compare:
        vs = variants()
        cols = [("g1", w) for w in W_CODE] + [("-1", w) for w in W_CODE]
        fig, ax = plt.subplots(len(vs), 1 + len(cols), figsize=(1.45 * (1 + len(cols)), 1.5 * len(vs)), squeeze=False)
        for i, v in enumerate(vs):
            cell(ax[i, 0], f"{stem}/recon.png", "codec recon" if i == 0 else "")
            ax[i, 0].set_ylabel(v, fontsize=6)
            for j, (nm, w) in enumerate(cols, 1):
                ww = w if v != "dct" else {0.5: 1.0, 1.0: 2.0, 2.0: 3.0, 3.0: 4.0}[w]
                f = f"{stem}/{v}__w{ww:g}__{nm}.png"
                r = key.loc[f]
                cell(ax[i, j], f, f"{nm} w={ww:g}\nLP {r.lpips:.2f} CL {r.clip_sim:.2f}")
        fig.suptitle(f"{stem}: variants (rows) at genotype g1 and corner -1; dct row uses w 1-4", fontsize=8, x=0.01, ha="left")
        fig.tight_layout(); fig.savefig(a.out / f"compare_{stem}.jpg", dpi=100, pil_kwargs={"quality": 85}); plt.close(fig)
    # per-image montages for the selected variants: rows = w, columns = orig | recon | 8 genotypes
    for v in a.montage:
        d = a.out / v; d.mkdir(exist_ok=True)
        ws = W_DCT if v == "dct" else W_CODE
        for stem in meta:
            fig, ax = plt.subplots(len(ws), 10, figsize=(15.5, 1.65 * len(ws)), squeeze=False)
            for i, w in enumerate(ws):
                cell(ax[i, 0], f"{stem}/orig.png", "original" if i == 0 else ""); ax[i, 0].set_ylabel(f"w_img = {w:g}", fontsize=8)
                cell(ax[i, 1], f"{stem}/recon.png", "codec recon" if i == 0 else "")
                for j, nm in enumerate(NAMES, 2):
                    f = f"{stem}/{v}__w{w:g}__{nm}.png"; r = key.loc[f]
                    cell(ax[i, j], f, (f"{nm}\n" if i == 0 else "") + f"LPIPS {r.lpips:.2f} CLIP {r.clip_sim:.2f}")
            fig.suptitle(f"{v} | {stem} | m_max 0.2; g1-g6 ~ U[-1,1]^16 (seed 0), corners +1 / -1", fontsize=8, x=0.01, ha="left")
            fig.tight_layout(); fig.savefig(d / f"{stem}.jpg", dpi=100, pil_kwargs={"quality": 85}); plt.close(fig)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["render", "clip", "report", "struct"])
    ap.add_argument("--cache", type=Path, required=True)
    ap.add_argument("--out", type=Path, default=Path("docs/figs/calib/content_block"))
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    ap.add_argument("--threads", type=int, default=16)
    ap.add_argument("--batch", type=int, default=16)
    ap.add_argument("--compare", nargs="*", default=[])
    ap.add_argument("--montage", nargs="*", default=[])
    ap.add_argument("--clip-device", default="cuda" if torch.cuda.is_available() else "cpu",
                    help="clip: cuda runs the vision tower in fp16 (default); cpu in fp32")
    ap.add_argument("--clip-repo", default=CLIP_REPO, choices=[CLIP_REPO, CLIP_REPO_H])
    ap.add_argument("--clip-out", default="clip.csv", help="clip: output file in the cache")
    ap.add_argument("--variants", nargs="*", default=[], help="clip: only these variants")
    a = ap.parse_args()
    {"render": render, "clip": clip, "report": report, "struct": struct}[a.cmd](a)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
