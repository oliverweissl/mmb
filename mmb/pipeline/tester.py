"""VLM boundary tester — the main orchestrator."""

from __future__ import annotations

import json
import logging
from pathlib import Path
from time import time
from typing import Any, Sequence

import numpy as np
import torch
import torch.nn.functional as F
from numpy.typing import NDArray
from PIL import Image
from mmb.core import SMOO
from torch import Tensor
from tqdm import tqdm

from mmb import distlock
from mmb.pipeline.seed_context import apply_seed_filter, build_context_meta, seed_target_class
from mmb.pipeline.artifacts import EVOLUTIONARY_SCHEMA_VERSION, ParquetBuffer
from mmb.manipulators.vlm_manipulator import VLMManipulator
from mmb.core import CriterionCollection
from mmb.objectives.targeted_balance import kway_margin
from mmb.optimizers.real_pymoo_optimizer import RealPymooOptimizer
from mmb.optimizers.sparse_sampling import build_sampler_from_config

from mmb.pipeline.config import ExperimentConfig, SeedTriple

logger = logging.getLogger(__name__)


def effective_prompt_template(seed: SeedTriple, config: ExperimentConfig) -> str:
    """Per-seed prompt override (grounding referent) → else the global template."""
    if seed.metadata and seed.metadata.get("prompt_template"):
        return seed.metadata["prompt_template"]
    return config.prompt_template


def effective_candidates(seed: SeedTriple) -> tuple[str, ...] | None:
    """Per-seed candidate list override (slot_items) → else ``None``."""
    cands = (seed.metadata or {}).get("candidates")
    return tuple(cands) if cands else None


def question_differs(q: str, q0: str) -> bool:
    """Decoded question differs from the seed question (case, surrounding and repeated whitespace ignored)."""
    norm = lambda s: " ".join(str(s).split()).casefold()  # noqa: E731
    return norm(q) != norm(q0)


def pil_to_tensor(img: Image.Image) -> Tensor:
    """Convert a PIL image to a ``(C, H, W)`` float tensor in ``[0, 1]``."""
    arr = np.array(img).astype(np.float32) / 255.0
    if arr.ndim == 2:
        arr = arr[:, :, np.newaxis]
    return torch.from_numpy(arr).permute(2, 0, 1)


def _fmt_metric(v: float) -> str:
    """Compact, scale-aware formatter for pbar postfix values."""
    if v is None or not np.isfinite(v):
        return "nan"
    if v == 0.0:
        return "0"
    if abs(v) >= 1e-3:
        return f"{v:.3f}"
    return f"{v:.2e}"


def build_trace_rows(
    seed_idx: int,
    gen: int,
    genotypes: NDArray,
    logits: Tensor,
    texts: list[str],
    cache_hits: list[bool],
    batched_results: dict[str, Any],
    batched_fitness: tuple,
    target_classes: tuple[int, int],
    categories: tuple[str, ...],
) -> list[dict[str, Any]]:
    """Build per-individual trace rows (pure — no side effects)."""
    idx_a, idx_b = target_classes

    probs = F.softmax(logits, dim=-1)

    pair_lp = logits[:, [idx_a, idx_b]]
    pair_probs = F.softmax(pair_lp, dim=-1)

    fitness_names = list(batched_results.keys())
    return [
        {
            "seed_id": seed_idx,
            "generation": gen,
            "individual": i,
            "genotype": genotypes[i].tolist(),
            "logprobs": logits[i].tolist(),
            "probs": probs[i].tolist(),
            "decoded_text": texts[i],
            "cache_hit": cache_hits[i],
            "predicted_class": categories[int(logits[i].argmax())],
            "p_class_a": float(pair_probs[i, 0]),
            "p_class_b": float(pair_probs[i, 1]),
            **{
                f"fitness_{name}": float(batched_fitness[j][i])
                for j, name in enumerate(fitness_names)
            },
        }
        for i in range(len(genotypes))
    ]


def _genotype_meta(manipulator) -> dict[str, Any]:
    """Genotype layout for stats.json"""
    out: dict[str, Any] = {"genotype": "integer"}
    try:
        if getattr(manipulator, "is_continuous", True) is False:
            raise ValueError("integer sub-manipulators")
        from mmb.optimizers.genotype import GenotypeSpace
        sp = GenotypeSpace.from_manipulator(manipulator)
        if sp.n_var == 0 or len(sp.xu) != sp.n_var:
            raise ValueError("no real-coded genotype")
        out.update(genotype="real", xl=sp.xl.tolist(), xu=sp.xu.tolist(),
                   image_slice=[sp.image_slice.start, sp.image_slice.stop],
                   text_slice=[sp.text_slice.start, sp.text_slice.stop],
                   w_img=sp.w_img, w_txt=sp.w_txt)
    except Exception:  # noqa: BLE001 -- legacy integer manipulator
        pass
    gb = getattr(manipulator, "gene_bounds", None)
    if gb is not None:
        out["gene_bounds"] = np.asarray(gb).tolist()
    out["image_dim"] = getattr(manipulator, "image_dim", None)
    out["text_dim"] = getattr(manipulator, "text_dim", None)
    return out


def config_snapshot(config: ExperimentConfig) -> dict[str, Any]:
    """JSON-safe dump of the full experiment config (Paths/enums as str)."""
    import dataclasses
    return json.loads(json.dumps(dataclasses.asdict(config), default=str))


def run_meta(config: ExperimentConfig) -> dict[str, Any]:
    """Analysis keys for one run"""
    opt = config.optimizer
    return {
        **dict(config.tags),
        "rng_seed": config.seed,
        "algorithm": opt.algorithm,
        "boundary_objective": opt.boundary_objective,
        "proximity_only": opt.proximity_only,
        "sampling_mode": opt.sampling.mode,
        "modality": config.modality,
        "sut_model_id": config.sut.model_id,
        "eval_budget": config.generations * config.pop_size,
    }


def build_stats(
    seed_idx: int,
    seed: SeedTriple,
    config: ExperimentConfig,
    manipulator: VLMManipulator,
    n_pareto: int,
    runtime: float,
    scored_categories: tuple[str, ...],
    pair: tuple[str, str],
    target_classes: tuple[int, int],
    cache_stats: dict[str, int],
) -> dict[str, Any]:
    """Build stats metadata dict (pure)."""
    out: dict[str, Any] = {
        "schema_version": EVOLUTIONARY_SCHEMA_VERSION,
        "seed_idx": seed_idx,
        "class_a": seed.class_a,
        "class_b": seed.class_b,
        "prompt_template": config.prompt_template,
        "answer_format": config.answer_format,
        "runtime_seconds": runtime,
        "generations": config.generations,
        "pop_size": config.pop_size,
        **_genotype_meta(manipulator),
        "categories": list(scored_categories),
        "pair": list(pair),
        "target_classes": list(target_classes),
        "n_categories_scored": len(scored_categories),
        "categories_universe": list(config.categories),
        "n_categories_universe": len(config.categories),
        "n_pareto": n_pareto,
        "cache_hits": cache_stats["hits"],
        "cache_misses": cache_stats["misses"],
        "model_id": config.sut.model_id,
        "seed_selection_mode": config.seeds.mode,
        "image_preset": config.image.preset,
        "search_scoring": ("canonical" if not getattr(config.sut, "batched_scoring", False)
                           and int(config.image.decode_batch_size) == 1 and int(config.text.batch_size) == 1
                           else "batched"),
        "text_batch_size": int(config.text.batch_size),
        "image_decode_batch_size": int(config.image.decode_batch_size),
        "label_logprob": config.sut.label_logprob,
        "image_backend": config.image.backend,
        "image_latent_basis": config.image.latent.basis,
        "image_latent_d": config.image.latent.d,
        "image_latent_m_max": config.image.latent.m_max,
        "device": config.device,
    }
    if config.seeds.mode == "slot_items" and config.seeds.slot_items is not None:
        out["slot_items_n_items"] = len(config.seeds.slot_items.items)
    if seed.metadata is not None:
        out["seed_metadata"] = dict(seed.metadata)
    return out


class VLMBoundaryTester(SMOO):
    """Multi-objective boundary tester for Vision-Language Models."""

    _manipulator: VLMManipulator
    _optimizer: RealPymooOptimizer

    def __init__(
        self,
        *,
        sut,
        manipulator: VLMManipulator,
        optimizer: RealPymooOptimizer,
        objectives: CriterionCollection,
        config: ExperimentConfig,
    ) -> None:
        super().__init__(
            sut=sut,
            manipulator=manipulator,
            optimizer=optimizer,
            objectives=objectives,
            restrict_classes=None,
            use_wandb=False,
        )
        self._config = config
        self._canonical_search = (not getattr(config.sut, "batched_scoring", False)
                                  and int(getattr(config.image, "decode_batch_size", 1)) == 1
                                  and int(getattr(config.text, "batch_size", 1)) == 1)
        if not self._canonical_search:
            logger.warning(
                "!!! NON-CANONICAL SEARCH SCORING (sut.batched_scoring=%s, image.decode_batch_size=%s, "
                "text.batch_size=%s): g depends on the batch composition (up to ~0.55 nats on InternVL / Ministral; "
                "batched SONAR decoding can render a different question). The study uses canonical scoring: set "
                "sut.batched_scoring: false, image.decode_batch_size: 1 and text.batch_size: 1. !!!",
                getattr(config.sut, "batched_scoring", False), getattr(config.image, "decode_batch_size", None),
                getattr(config.text, "batch_size", None))

        names = list(objectives.names)
        self._has_matrix_dist = any(
            n.startswith("MatrixDistance") for n in names
        )
        self._has_text_dist = "TextDist" in names


    def test(
        self,
        seeds: Sequence[SeedTriple],
    ) -> None:
        """Run boundary testing for all seeds."""
        indexed_seeds = apply_seed_filter(
            list(seeds), self._config.seeds.filter_indices,
        )


        if not indexed_seeds:
            logger.warning("No seeds after filter — nothing to test.")
            return

        n_gens = self._config.generations
        pbar = tqdm(total=n_gens, unit="gen", position=0)

        for pos, (seed_idx, seed) in enumerate(indexed_seeds):
            pbar.reset()
            pbar.set_description(
                f"[{pos + 1}/{len(indexed_seeds)}] "
                f"seed_{seed_idx} {seed.class_a} vs {seed.class_b}"
            )
            self._run_seed(seed_idx, seed, pbar)
            self._optimizer.reset()
            self._cleanup()

        pbar.close()


    def _run_seed(
        self,
        seed_idx: int,
        seed: SeedTriple,
        pbar: tqdm,
        run_dir: Path | None = None,
    ) -> None:
        start_time = time()

        pair = (seed.class_a, seed.class_b)
        full_categories = tuple(self._config.categories)

        seed_candidates = effective_candidates(seed)
        if seed_candidates is not None:
            scored_categories = seed_candidates
            target_classes = (
                seed_candidates.index(seed.class_a),
                seed_candidates.index(seed.class_b),
            )
            answer_categories: tuple[str, ...] = seed_candidates
        else:
            scored_categories = pair
            target_classes = (0, 1)
            answer_categories = pair
        self._seed_question = effective_prompt_template(seed, self._config)
        self._truth_idx = target_classes[0]  # truth = class_a; g = lp[truth] - max over the other options
        self._extra_rows: list[dict[str, Any]] = []

        answer_suffix = self._config.answer_format.format(
            categories=", ".join(answer_categories),
        )
        self._current_categories = tuple(scored_categories)

        target_class = seed_target_class(seed)
        prompt_template = effective_prompt_template(seed, self._config)
        protect = (seed.metadata or {}).get("protect_words") or None
        self._manipulator.prepare(
            seed.image,
            prompt_template,
            exclude_words=frozenset(w.lower() for w in protect) if protect else None,
            target_class=target_class,
            origin_class=seed.class_a,
        )

        if self._sut.text_embedder is not None:
            self._anchor_text_embedding = self._sut.text_embedder.embed(
                prompt_template,
            )
        else:
            self._anchor_text_embedding = None

        self._optimizer.set_sampling(build_sampler_from_config(self._config.optimizer.sampling,
                                                               seed=self._config.seed))
        self._optimizer.set_space(self._manipulator)

        if True:  # origin always built: diagnostic image magnitude for every arm
            origin_tensor = pil_to_tensor(self._manipulator.baseline_image())
        else:
            origin_tensor = None

        self._anchor_eval = None
        try:
            zero = self._zero_genotypes(2)
            a_imgs, a_txts = self._manipulator.manipulate(candidates=None, weights=zero)
            with distlock.lock(self._sut.device_str):
                a_lp = self._sut.process_input(
                    a_imgs[0], text=a_txts[0] + answer_suffix,
                    categories=scored_categories,
                )
            a_lp = [float(v) for v in a_lp.flatten().tolist()]
            t = self._truth_idx
            self._anchor_eval = {
                "anchor_logprobs": a_lp,
                "anchor_g": float(kway_margin(a_lp, t)),
                "anchor_argmax": scored_categories[int(np.argmax(a_lp))],
            }
            from PIL import Image as _Image
            gray = _Image.new("RGB", a_imgs[0].size, (128, 128, 128))
            with distlock.lock(self._sut.device_str):
                p_lp = self._sut.process_input(
                    gray, text=a_txts[0] + answer_suffix,
                    categories=scored_categories,
                )
            p_lp = [float(v) for v in p_lp.flatten().tolist()]
            self._anchor_eval["prior_logprobs"] = p_lp
            self._anchor_eval["prior_g"] = float(kway_margin(p_lp, t))
        except Exception as exc:  # noqa: BLE001 -- reference eval must not kill a run
            logger.warning("anchor reference evaluation failed: %s", exc)

        if run_dir is None:
            run_dir = (
                self._config.save_dir
                / f"{self._config.name}_seed_{seed_idx}_{int(start_time)}"
            )
        run_dir.mkdir(parents=True, exist_ok=True)
        self._run_dir = run_dir
        self._first_cross_saved = False
        self._eval_counter = 0
        self._answer_suffix = answer_suffix

        parquet_metadata: dict[bytes, bytes] = {
            b"schema_version": str(EVOLUTIONARY_SCHEMA_VERSION).encode(),
            b"pipeline": b"smoo",
            b"categories": json.dumps(list(scored_categories)).encode(),
            b"pair": json.dumps(list(pair)).encode(),
            b"target_classes": json.dumps(list(target_classes)).encode(),
        }

        trace_buf = ParquetBuffer(
            run_dir / "trace.parquet",
            flush_interval=100,
            file_metadata=parquet_metadata,
        )
        conv_buf = ParquetBuffer(
            run_dir / "convergence.parquet",
            flush_interval=1,
            file_metadata=parquet_metadata,
        )

        try:
            for gen in range(self._config.generations):
                gen_start = time()

                gen_traces = self._run_generation(
                    seed_idx, gen, target_classes, origin_tensor,
                    scored_categories, answer_suffix,
                )

                if gen_traces:
                    trace_buf.append_many(gen_traces)

                pareto = self._optimizer.best_candidates
                pareto_fitness = np.array([c.fitness for c in pareto])
                obj_names = list(self._objectives.results.keys())

                conv_row: dict[str, Any] = {
                    "generation": gen,
                    "n_pareto": len(pareto),
                    "wall_time": time() - gen_start,
                }
                for j, name in enumerate(obj_names):
                    conv_row[f"pareto_min_{name}"] = float(
                        pareto_fitness[:, j].min()
                    )
                    conv_row[f"pareto_mean_{name}"] = float(
                        pareto_fitness[:, j].mean()
                    )

                if "TgtBal" in obj_names:
                    tgtbal_j = obj_names.index("TgtBal")
                    best_idx = int(np.argmin(pareto_fitness[:, tgtbal_j]))
                    for j, name in enumerate(obj_names):
                        conv_row[f"pareto_atbest_TgtBal_{name}"] = float(
                            pareto_fitness[best_idx, j]
                        )
                else:
                    best_idx = None

                pop_fitness = {name: [] for name in obj_names}
                for row in gen_traces:
                    for name in obj_names:
                        pop_fitness[name].append(row[f"fitness_{name}"])
                for name in obj_names:
                    vals = np.array(pop_fitness[name])
                    conv_row[f"pop_min_{name}"] = float(vals.min())
                    conv_row[f"pop_mean_{name}"] = float(vals.mean())

                conv_buf.append(conv_row)

                postfix: dict[str, Any] = {"pareto": len(pareto)}
                if best_idx is not None:
                    postfix["bal"] = _fmt_metric(
                        conv_row["pareto_atbest_TgtBal_TgtBal"]
                    )
                    for name in obj_names:
                        if name == "TgtBal":
                            continue
                        short = (
                            "img" if name.startswith("MatrixDistance_")
                            else "txt" if "Text" in name
                            else name
                        )
                        postfix[f"@{short}"] = _fmt_metric(
                            conv_row[f"pareto_atbest_TgtBal_{name}"]
                        )
                postfix["t"] = f"{time() - gen_start:.0f}s"
                pbar.set_postfix(postfix)
                pbar.update(1)
        finally:
            trace_buf.close()
            conv_buf.close()

        runtime = time() - start_time
        self._finalize_seed_output(
            seed_idx, seed, run_dir,
            scored_categories, pair, target_classes,
            answer_suffix, runtime,
        )


    def _n_var(self) -> int:
        if getattr(self._optimizer, "space", None) is not None:
            return self._optimizer.space.n_var
        return len(self._manipulator.xl)

    def _zero_genotypes(self, n: int) -> NDArray:
        """n copies of the unedited genotype (all-zero, float64)."""
        return np.zeros((n, self._n_var()), dtype=np.float64)

    def _geno_array(self, g) -> NDArray:
        return np.asarray(g, dtype=np.float64)

    def _geno_list(self, g) -> list:
        return self._geno_array(g).tolist()

    def _canonical(self, genos: NDArray, stage: str) -> tuple[NDArray, NDArray]:
        """Canonical K-way margin g and log-prob vector per genotype, each rendered and scored alone (single-path SUT
        call). Every call is outside the search budget and is logged with its stage to canonical_trace.parquet."""
        cats, t = tuple(self._current_categories), self._truth_idx
        gs, lps = [], []
        for G in np.atleast_2d(np.asarray(genos, dtype=np.float64)):
            ims, txs = self._manipulator.manipulate(candidates=None, weights=G[None])
            with distlock.lock(self._sut.device_str):
                lp = self._sut.process_input(ims[0], text=txs[0] + self._answer_suffix, categories=cats)
            lp = lp.float().cpu().numpy().ravel()
            g = float(kway_margin(lp, t))
            self._extra_rows.append({"call": len(self._extra_rows), "stage": stage, "genotype": G.tolist(),
                                     "logprobs": lp.tolist(), "g": g, "argmax": int(lp.argmax()),
                                     "flipped": int(lp.argmax()) != t, "decoded_text": txs[0]})
            gs.append(g)
            lps.append(lp)
        return np.asarray(gs), np.asarray(lps)

    def _canonical_g(self, genos: NDArray, stage: str = "stage1_confirm") -> NDArray:
        return self._canonical(genos, stage)[0]

    def _posthoc_line(self, G: NDArray, eps: float, k: int = 16, max_rounds: int = 4):
        """Stage-1 common-scale bisection on scale(G, lam) outside the budget, for a failure the search found too late
        to bisect itself (or whose own pair did not confirm canonically)."""
        sp = self._optimizer.space
        tau = float(self._config.optimizer.mmba.tau)
        lo, hi, lo_g, hi_g, calls = 0.0, 1.0, None, None, 0
        for _ in range(max_rounds):
            if hi - lo <= eps:
                break
            n = int(min(k, max(1, np.ceil((hi - lo) / eps) - 1)))   # no refinement past eps
            lams = np.linspace(lo, hi, n + 2)[1:-1]
            gs = self._canonical_g(np.stack([sp.scale(G, l) for l in lams]), "stage1_posthoc")
            calls += len(lams)
            cr = gs < -tau
            if cr.any():
                j = int(np.argmin(np.where(cr, lams, np.inf)))
                hi, hi_g = float(lams[j]), float(gs[j])
            below = (~cr) & (lams < hi)
            if below.any():
                j = int(np.argmax(np.where(below, lams, -np.inf)))
                lo, lo_g = float(lams[j]), float(gs[j])
        return sp.scale(G, lo), lo_g, sp.scale(G, hi), hi_g, hi - lo, calls, lo, hi

    def _mags(self, x: NDArray) -> dict[str, Any]:
        sp = self._optimizer.space
        return {"magnitude": float(sp.magnitude(x)), "mag_image": float(sp.block_magnitude(x, "image")),
                "mag_text": float(sp.block_magnitude(x, "text")),
                "n_edits": int(np.count_nonzero(x[sp.magnitude_mask]))}

    def _stage_outputs(self, run_dir: Path, rows: list[dict]) -> dict[str, Any]:
        """Stage 1 output (boundary pair at lambda*, canonically confirmed) and stage 2 (isolation) of one run.

        min_cross.*: the smallest-magnitude in-budget failure. stage1_boundary_pair.json / stage1_on.png /
        stage1_off.png: the weakest failing common scale lambda* and the strongest passing one below it.
        stage2_isolation.json / stage2_*.png: modality class and per-part witnesses (mmb/pipeline/isolation.py).
        Returns the short summary merged into stats.json."""
        from mmb.pipeline.isolation import isolate
        sp = self._optimizer.space
        eps = self._config.optimizer.mmba.eps
        tau = float(self._config.optimizer.mmba.tau)
        t = self._truth_idx
        suffix = self._answer_suffix

        def crosses(g):
            return g < -tau

        cands = []
        for kk, rr in enumerate(rows):
            gg = float(kway_margin(np.asarray(rr["logprobs"], float), t))
            if crosses(gg):
                cands.append((float(sp.magnitude(np.asarray(rr["genotype"], float))), abs(gg), kk, rr, gg))
        cands.sort(key=lambda z: z[:3])
        if not cands:
            info = {"failure": False, "confirmed": False, "pair_source": "none", "nb_extra_calls": 0,
                    "eps": eps, "tau": tau}
            with open(run_dir / "stage1_boundary_pair.json", "w") as f:
                json.dump(info, f, indent=2)
            logger.info("stage1: no failure within the budget")
            return {"stage1": info, "stage2": None}
        _, _, k, r, g_c = cands[0]
        C = np.asarray(r["genotype"], float)
        calls = 0
        g_c_canon = float(self._canonical_g(C[None])[0]); calls += 1
        canonical_consistent = abs(g_c_canon - float(g_c)) <= 1e-4 if self._canonical_search else None
        if canonical_consistent is False:
            logger.error("canonical search but the in-budget failure re-scores differently: trace g=%.5f, "
                         "canonical g=%.5f (%s)", g_c, g_c_canon, run_dir)

        pair = getattr(self._optimizer, "boundary_pair", None)
        info: dict[str, Any] = {"failure": True}
        on = off = None
        if pair is not None:                      # MMBA's own stage-1 bisection: confirm on the canonical path
            on_p, off_p = np.asarray(pair["on"], float), np.asarray(pair["off"], float)
            g_on_c, g_off_c = self._canonical_g(np.stack([on_p, off_p]))
            calls += 2
            if crosses(g_on_c) and not crosses(g_off_c):
                on, off, on_g, off_g = on_p, off_p, float(g_on_c), float(g_off_c)
                info.update(pair_source="own_bisection", line="global", gap=pair["gap"], lam_on=pair["lam_on"],
                            lam_off=pair["lam_off"], own_bisection_confirmed=True)
        if on is None:                            # canonical bisection from the smallest confirmed failure
            base = None
            for _, _, _, rr, _ in cands[:8]:
                Gc = np.asarray(rr["genotype"], float)
                if Gc is C:
                    gc = g_c_canon
                else:
                    gc = float(self._canonical_g(Gc[None])[0]); calls += 1
                if crosses(gc):
                    base = Gc
                    break
            if base is not None:
                off, off_g, on, on_g, gap, pc, lo, hi = self._posthoc_line(base, eps)
                calls += pc
                if on_g is None:
                    on_g = float(self._canonical_g(on[None])[0]); calls += 1
                if off_g is None:                 # lam 0: the clean seed
                    off_g = float(self._anchor_eval["anchor_g"])
                info.update(pair_source="posthoc_bisection", line="global", gap=gap, lam_on=hi, lam_off=lo,
                            own_bisection_confirmed=False if pair is not None else None)
            else:
                info.update(pair_source="none", own_bisection_confirmed=False if pair is not None else None)
        info.update(nb_extra_calls=calls, confirmed=on is not None,
                    search_scoring="canonical" if self._canonical_search else "batched",
                    canonical_consistent=canonical_consistent, eps=eps, tau=tau)
        if self._canonical_search and pair is not None and info.get("own_bisection_confirmed") is False:
            info["canonical_consistent"] = False
            logger.error("canonical search but MMBA's stage-1 pair did not confirm canonically (%s)", run_dir)

        imgs, txts = self._manipulator.manipulate(candidates=None, weights=np.stack([C, C]))
        imgs[0].save(run_dir / "min_cross.png")
        with open(run_dir / "min_cross.json", "w") as f:
            json.dump({"eval_idx": k + 1, "generation": r["generation"], "individual": r["individual"],
                       "within_budget": True, "g": float(g_c), "g_canonical": g_c_canon,
                       "confirmed": bool(crosses(g_c_canon)), **self._mags(C), "text": txts[0],
                       "full_prompt": txts[0] + suffix, "genotype": C.tolist()}, f, indent=2)
        if on is None:
            with open(run_dir / "stage1_boundary_pair.json", "w") as f:
                json.dump(info, f, indent=2)
            logger.info("stage1: failure did not confirm canonically; no boundary pair")
            return {"stage1": info, "stage2": None}

        imgs, txts = self._manipulator.manipulate(candidates=None, weights=np.stack([on, off]))
        imgs[0].save(run_dir / "stage1_on.png")
        imgs[1].save(run_dir / "stage1_off.png")
        q0 = self._seed_question
        info.update(text_differs=txts[0] != txts[1], seed_question=q0,
                    on={"g": float(on_g), **self._mags(on), "text": txts[0], "genotype": on.tolist(),
                        "text_differs": question_differs(txts[0], q0)},
                    off={"g": float(off_g), **self._mags(off), "text": txts[1], "genotype": off.tolist(),
                         "text_differs": question_differs(txts[1], q0)})
        with open(run_dir / "stage1_boundary_pair.json", "w") as f:
            json.dump(info, f, indent=2)
        logger.info("stage1: boundary pair lam*=%.4f (gap %.1e, %s), g_on=%.3f g_off=%.3f, %d extra calls",
                    info["lam_on"], info["gap"], info["pair_source"], on_g, off_g, calls)

        n0 = len(self._extra_rows)
        iso = isolate(lambda G, stage: self._canonical_g(G, stage), sp, on,
                      g0=float(self._anchor_eval["anchor_g"]), eps=eps, tau=tau)
        iso["calls"] = len(self._extra_rows) - n0
        iso["seed_question"] = q0
        _, p_txts = self._manipulator.manipulate(
            candidates=None, weights=np.stack([sp.scale_block(on, 0.0, "text"), sp.scale_block(on, 0.0, "image"), on]))
        for key, q in zip(("img", "txt", "both"), p_txts):   # the question each classification input asks
            iso[f"question_{key}"] = q
            iso[f"text_differs_{key}"] = question_differs(q, q0)
        for bi in iso["bisections"]:
            stem = f"stage2_{bi['part']}_{bi['other']}"
            w_imgs, w_txts = self._manipulator.manipulate(
                candidates=None, weights=np.stack([bi["on"]["genotype"], bi["off"]["genotype"]]))
            w_imgs[0].save(run_dir / f"{stem}_on.png")
            w_imgs[1].save(run_dir / f"{stem}_off.png")
            bi["on"].update(**self._mags(np.asarray(bi["on"]["genotype"])), text=w_txts[0],
                            text_differs=question_differs(w_txts[0], q0))
            bi["off"].update(**self._mags(np.asarray(bi["off"]["genotype"])), text=w_txts[1],
                             text_differs=question_differs(w_txts[1], q0))
        with open(run_dir / "stage2_isolation.json", "w") as f:
            json.dump(iso, f, indent=2)
        logger.info("stage2: class=%s g0=%.3f g_img=%.3f g_txt=%.3f g_both=%.3f interaction=%.3f, "
                    "flip strengths %s, %d calls", iso["class"], iso["g0"], iso["g_img"], iso["g_txt"],
                    iso["g_both"], iso["interaction"],
                    {f"{b['part']}|{b['other']}": round(b["mu_on"], 4) for b in iso["bisections"]}, iso["calls"])
        return {"stage1": {kk: v for kk, v in info.items() if kk not in ("on", "off")},
                "stage2": {kk: v for kk, v in iso.items() if kk != "bisections"}}

    def _save_stage_outputs(self, run_dir) -> dict[str, Any]:
        import pyarrow.parquet as pq
        tp = run_dir / "trace.parquet"
        if getattr(self, "_anchor_eval", None) is None or not tp.exists():
            return {}
        rows = pq.read_table(tp, columns=["generation", "individual", "genotype", "logprobs"]).to_pylist()
        return self._stage_outputs(run_dir, rows)

    def _maybe_save_first_cross(self, gen, genotypes, images, texts, g):
        """Save the first evaluated individual whose answer flipped (K-way margin g < 0; first_cross.png/.json)."""
        n = len(texts)
        start = getattr(self, "_eval_counter", 0)
        self._eval_counter = start + n
        if getattr(self, "_anchor_eval", None) is None or getattr(self, "_first_cross_saved", True):
            return
        hits = np.flatnonzero(g < 0)
        if len(hits) == 0:
            return
        i = int(hits[0])
        run_dir = self._run_dir
        images[i].save(run_dir / "first_cross.png")
        with open(run_dir / "first_cross.json", "w") as f:
            json.dump({
                "eval_idx": start + i + 1,
                "generation": gen,
                "individual": i,
                "g": float(g[i]),
                "text": texts[i],
                "full_prompt": texts[i] + self._answer_suffix,
                "genotype": self._geno_list(genotypes[i]),
            }, f, indent=2)
        self._first_cross_saved = True

    def _run_generation(
        self,
        seed_idx: int,
        gen: int,
        target_classes: tuple[int, int],
        origin_tensor: Tensor,
        categories: tuple[str, ...],
        answer_suffix: str,
    ) -> list[dict[str, Any]]:
        """Evaluate one generation and advance the optimizer."""
        genotypes = self._optimizer.get_x_current()

        images, texts = self._manipulator.manipulate(
            candidates=None, weights=genotypes,
        )

        logits_list: list[Tensor] = []
        cache_hits: list[bool] = []
        with distlock.lock(self._sut.device_str):
            for img, txt in zip(images, texts):
                logits_list.append(
                    self._sut.process_input(
                        img, text=txt + answer_suffix, categories=categories,
                    )
                )
                cache_hits.append(self._sut.last_call_cached)
        logits = torch.stack(logits_list)
        g = kway_margin(logits, self._truth_idx).float().cpu().numpy()
        argmax = logits.argmax(dim=-1).cpu().numpy()
        stages = list(getattr(self._optimizer, "row_stages", [None] * len(genotypes)))  # stage-1 step per row
        self._maybe_save_first_cross(gen, genotypes, images, texts, g)
        if hasattr(self._optimizer, "observe_margin"):
            self._optimizer.observe_margin(g)

        if self._has_matrix_dist:
            perturbed_batch = torch.stack(
                [pil_to_tensor(img) for img in images]
            )
            origin_batch = origin_tensor.unsqueeze(0).expand_as(perturbed_batch)
            images_arg: list | None = [origin_batch, perturbed_batch]
        else:
            images_arg = None

        text_kwargs: dict = {}
        if self._has_text_dist:
            if self._sut.text_embedder is not None:
                text_distances = self._sut.text_embedder.cosine_distances_to(
                    self._anchor_text_embedding, texts,
                )
            else:
                import numpy as _np
                text_distances = _np.zeros(len(texts), dtype=_np.float32)
            text_kwargs["text_distances"] = text_distances

        self._objectives.evaluate_all(
            images=images_arg,
            logits=logits,
            target_classes=target_classes,
            batch_dim=0,
            **text_kwargs,
        )

        batched_results = self._objectives.results
        fitness = tuple(
            f.cpu().numpy() if isinstance(f, Tensor) else np.asarray(f)
            for f in batched_results.values()
        )

        self._optimizer.assign_fitness(fitness)
        self._optimizer.update()

        diag_img = [float("nan")] * len(texts)
        if origin_tensor is not None:
            pert = torch.stack([pil_to_tensor(img) for img in images]).float()
            orig = origin_tensor.unsqueeze(0).float()
            diag_img = ((pert - orig) ** 2).flatten(1).mean(1).sqrt().cpu().tolist()
        diag_txt = [float("nan")] * len(texts)
        if self._sut.text_embedder is not None and getattr(self, "_anchor_text_embedding", None) is not None:
            diag_txt = [float(v) for v in self._sut.text_embedder.cosine_distances_to(
                self._anchor_text_embedding, texts)]

        rows = build_trace_rows(
            seed_idx, gen, genotypes, logits, texts, cache_hits,
            batched_results, fitness,
            target_classes, categories,
        )
        for r, di, dt, gi, ai, st in zip(rows, diag_img, diag_txt, g, argmax, stages):
            r.update(diag_img_rms=di, diag_txt_cosdist=dt, stage=st, g=float(gi), argmax=int(ai),
                     flipped=bool(int(ai) != self._truth_idx))
        return rows


    def _finalize_seed_output(
        self,
        seed_idx: int,
        seed: SeedTriple,
        run_dir: Path,
        scored_categories: tuple[str, ...],
        pair: tuple[str, str],
        target_classes: tuple[int, int],
        answer_suffix: str,
        runtime: float,
    ) -> None:
        """Write non-streaming seed artefacts."""
        candidates_list = list(self._optimizer.best_candidates)
        _seen: set = set()
        _uniq = []
        for c in candidates_list:
            key = tuple(np.round(np.asarray(c.fitness, dtype=float), 9).tolist())
            if key not in _seen:
                _seen.add(key); _uniq.append(c)
        candidates_list = _uniq
        if candidates_list:
            genotypes = np.stack(
                [self._geno_array(c.solution) for c in candidates_list]
            )
            n_keep = len(candidates_list)
            if n_keep == 1:
                genotypes = np.tile(genotypes, (2, 1))
            imgs, txts = self._manipulator.manipulate(
                candidates=None, weights=genotypes,
            )
            for i, (cand, img, txt) in enumerate(
                zip(candidates_list, imgs[:n_keep], txts[:n_keep])
            ):
                img.save(run_dir / f"pareto_{i}.png")
                with open(run_dir / f"pareto_{i}.json", "w") as f:
                    json.dump(
                        {
                            "genotype": self._geno_list(cand.solution),
                            "fitness": cand.fitness.tolist()
                            if isinstance(cand.fitness, np.ndarray)
                            else list(cand.fitness),
                            "text": txt,
                            "full_prompt": txt + answer_suffix,
                        },
                        f,
                        indent=2,
                    )

        stages = self._save_stage_outputs(run_dir)
        if self._extra_rows:
            import pyarrow as pa
            import pyarrow.parquet as pq
            pq.write_table(pa.Table.from_pylist(self._extra_rows), run_dir / "canonical_trace.parquet")

        seed.image.save(run_dir / "origin.png")
        try:
            self._manipulator.baseline_image().save(run_dir / "anchor_recon.png")
        except Exception as exc:  # noqa: BLE001 -- diagnostic artefact only
            logger.warning("could not save anchor_recon.png: %s", exc)

        stats = build_stats(
            seed_idx, seed, self._config, self._manipulator,
            len(self._optimizer.best_candidates),
            runtime, scored_categories, pair, target_classes,
            cache_stats=self._sut.cache_stats,
        )
        if getattr(self, "_anchor_eval", None):
            stats.update(self._anchor_eval)
        stats.update(stages, truth=scored_categories[self._truth_idx], truth_idx=self._truth_idx,
                     margin="kway: lp[truth] - max over the other options",
                     search_calls=self._eval_counter, extra_calls=len(self._extra_rows))
        stats["run_meta"] = run_meta(self._config)
        stats["config_snapshot"] = config_snapshot(self._config)
        with open(run_dir / "stats.json", "w") as f:
            json.dump(stats, f, indent=2)

        ctx_meta = build_context_meta(self._manipulator)
        with open(run_dir / "context.json", "w") as f:
            json.dump(ctx_meta, f, indent=2)

        logger.info(f"  Saved results to {run_dir}")
