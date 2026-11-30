"""Score validity proxies for every crossing run."""
from __future__ import annotations

import argparse
import hashlib
import json
import logging
import os
from pathlib import Path

import pandas as pd
from PIL import Image

from analysis.collect import _load_config, resolve_meta
from analysis.crossing_files import first_crossing, minimal_crossing
from analysis.validity.proxies import ProxyModels, image_proxies, text_proxies, word_edit_distance

logger = logging.getLogger(__name__)

ID_COLUMNS = ["item_id", "run_dir", "cell_id", "arm", "sut", "task", "rng_seed"]
CROSS_COLUMNS = ["first_cross_eval", "first_cross_gen", "g_at_cross"]
IMAGE_COLUMNS = ["img_clip_cos", "img_dino_cos", "img_lpips", "img_ssim"]
TEXT_COLUMNS = ["txt_minilm_cos", "txt_word_edit", "question_preserved", "question_keyword_sim",
                "question_content_kept", "txt_edited"]
MAG_COLUMNS = ["magnitude", "mag_image", "mag_text"]
PAIR_COLUMNS = ["has_partner", "pair_lpips", "pair_word_edit", "pair_txt_dist"]
COLUMNS = ID_COLUMNS + ["view"] + CROSS_COLUMNS + MAG_COLUMNS + ["img_ref"] + IMAGE_COLUMNS + TEXT_COLUMNS + PAIR_COLUMNS


def find_crossing_runs(root: Path) -> list[Path]:
    out = []
    for dirpath, _d, files in os.walk(root):
        if {"stats.json", "origin.png", "first_cross.png", "first_cross.json"} <= set(files):
            out.append(Path(dirpath))
    return sorted(out)


def object_word(stats: dict, fc: dict) -> str | None:
    for src in ((fc.get("meta") or {}), (stats.get("seed_metadata") or {}), stats, fc):
        if src.get("object"):
            return str(src["object"])
    return None


def original_question(stats: dict) -> str:
    return str((stats.get("seed_metadata") or {}).get("prompt_template") or stats.get("prompt_template") or "")


_CODEC = None
_RECON_CACHE: dict[str, Image.Image] = {}


def _codec():
    global _CODEC
    if _CODEC is None:
        from mmb.manipulators.image.codec import VQGANCodec
        from mmb.manipulators.image.loading import load_vqgan
        _CODEC = VQGANCodec(load_vqgan("f8-16384"), device="cpu")
    return _CODEC


def anchor_reference(run_dir: Path) -> tuple[Image.Image, str]:
    """The unedited input as the SUT sees it"""
    run_dir = Path(run_dir)
    saved = run_dir / "anchor_recon.png"
    if saved.exists():
        return Image.open(saved).convert("RGB"), "saved"
    raw = (run_dir / "origin.png").read_bytes()
    key = hashlib.sha1(raw).hexdigest()
    if key not in _RECON_CACHE:
        codec = _codec()
        _RECON_CACHE[key] = codec.decode(codec.encode(Image.open(run_dir / "origin.png").convert("RGB"))).convert("RGB")
    return _RECON_CACHE[key], "computed"


def pair_proxies(models: ProxyModels, run_dir: Path, cross_png: Path, cross_text: str) -> dict:
    """Distance across the boundary pair"""
    npng, njson = Path(run_dir) / "stage1_off.png", Path(run_dir) / "stage1_boundary_pair.json"
    if not (npng.is_file() and njson.is_file()):
        return {"has_partner": False}
    ntext = str((json.loads(njson.read_text()).get("off") or {}).get("text", ""))
    return {"has_partner": True,
            "pair_lpips": models.lpips(Image.open(cross_png).convert("RGB"), Image.open(npng).convert("RGB")),
            "pair_word_edit": word_edit_distance(cross_text, ntext),
            "pair_txt_dist": 0.0 if cross_text == ntext else 1.0 - models.minilm_cos(cross_text, ntext)}


def score_run(run_dir: Path, models: ProxyModels, root: Path | None = None, defaults: dict | None = None) -> dict:
    run_dir = Path(run_dir)
    stats = json.loads((run_dir / "stats.json").read_text())
    found = first_crossing(run_dir)
    if found is None:
        return []                                  # the run did not cross
    cross_png, cross_json = found
    fc = json.loads(cross_json.read_text())
    cfg = _load_config(run_dir, stats, Path(root) if root else run_dir)
    meta = resolve_meta(stats, cfg, defaults)
    seed_img, ref_kind = anchor_reference(run_dir)
    cross_img = Image.open(cross_png).convert("RGB")
    row = {
        "item_id": run_dir.name, "run_dir": str(run_dir),
        **{k: meta.get(k) for k in ("cell_id", "arm", "sut", "task", "rng_seed")},
        "first_cross_eval": fc.get("eval_idx"), "first_cross_gen": fc.get("generation"),
        "g_at_cross": fc.get("g"), "img_ref": ref_kind,
    }
    row["view"] = "first"
    row.update(image_proxies(models, seed_img, cross_img))
    row.update(text_proxies(models, original_question(stats), str(fc.get("text", "")), object_word(stats, fc)))
    out = [{c: row.get(c) for c in COLUMNS}]
    mc = minimal_crossing(run_dir)
    if mc is not None:                               # primary view: the run's smallest crossing (MMBA's output)
        mpng, mjson = mc
        mj = json.loads(mjson.read_text())
        r2 = dict(row, view="min", first_cross_eval=mj.get("eval_idx"), first_cross_gen=mj.get("generation"),
                  g_at_cross=mj.get("g"))
        r2.update(image_proxies(models, seed_img, Image.open(mpng).convert("RGB")))
        r2.update(text_proxies(models, original_question(stats), str(mj.get("text", "")), object_word(stats, fc)))
        r2.update({k: mj.get(k) for k in MAG_COLUMNS})
        r2.update(pair_proxies(models, run_dir, mpng, str(mj.get("text", ""))))
        out.append({c: r2.get(c) for c in COLUMNS})
    return out


def score_runs(root: Path, models: ProxyModels | None = None, defaults: dict | None = None) -> pd.DataFrame:
    models = models or ProxyModels()
    rows = []
    for rd in find_crossing_runs(Path(root)):
        try:
            rows.extend(score_run(rd, models, Path(root), defaults))
        except Exception as exc:  # noqa: BLE001
            logger.warning("skipping %s: %s", rd, exc)
    return pd.DataFrame(rows, columns=COLUMNS)


def _parse_kv(items):
    return {k.strip(): v.strip() for k, _, v in (i.partition("=") for i in items or [])}


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("runs_root", type=Path)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--default", action="append", default=[], metavar="KEY=VALUE")
    ap.add_argument("--offline", action="store_true", help="load models from the local cache only")
    args = ap.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    df = score_runs(args.runs_root, ProxyModels(local_files_only=args.offline), _parse_kv(args.default))
    args.out.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(args.out, index=False)
    logger.info("wrote %d crossing runs to %s", len(df), args.out)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
