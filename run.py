#!/usr/bin/env python3
"""Run a VLM boundary test from a single YAML config."""

from __future__ import annotations


import argparse
import logging
import os
from dataclasses import replace
from pathlib import Path


import dacite
import numpy as np
import yaml

from mmb.pipeline.seed_context import apply_seed_filter
from mmb.pipeline.resume import compute_resume_filter, default_seed_probe
from mmb.pipeline.bootstrap import init_shared_components, prepare_pipeline_seeds
from mmb.pipeline.config import ExperimentConfig, apply_modality, resolve_categories
from mmb.pipeline.imagenet import ImageNetCache
from mmb.pipeline.tester import VLMBoundaryTester
from mmb.pipeline.tester import effective_candidates
from mmb.manipulators.image_backend import ImageBackend
from mmb.manipulators.text import TextManipulator
from mmb.manipulators.vlm_manipulator import VLMManipulator
from mmb.core import CriterionCollection
from mmb.objectives.criteria import build_criteria
from mmb.optimizers.real_pymoo_optimizer import RealPymooOptimizer
from mmb.sut.vlm_sut import VLMSUT

logging.basicConfig(
    level=logging.WARNING,
    format="%(asctime)s %(name)s %(levelname)s  %(message)s",
    datefmt="%H:%M:%S",
)
logging.getLogger("mmb").setLevel(logging.INFO)
logging.getLogger(__name__).setLevel(logging.INFO)
logger = logging.getLogger(__name__)

_DACITE_CONFIG = dacite.Config(
    cast=[tuple, frozenset],
    type_hooks={
        Path: lambda v: Path(v).expanduser() if isinstance(v, str) else v,
    },
)


def load_config(cfg: dict) -> ExperimentConfig:
    """Build an :class:`ExperimentConfig` from a raw YAML dict."""
    return dacite.from_dict(ExperimentConfig, cfg, config=_DACITE_CONFIG)


def _disable_hub_kernels() -> None:
    """Hub kernels (the 'kernels' package, needed for Ministral's FP8 checkpoint) make transformers swap in JIT-compiled
    kernels for other families (e.g."""
    os.environ["USE_HUB_KERNELS"] = "NO"
    try:
        import transformers.integrations.hub_kernels as _hk
        _hk._TRANSFORMERS_USE_HUB_KERNELS = "NO"
        _hk._kernels_enabled = False
    except ImportError:
        pass


def _warm_up_numba() -> None:
    """Compile pymoo's numba (llvmlite) helpers before any SUT is loaded."""
    from mmb.optimizers.genotype import GenotypeSpace
    from mmb.optimizers.real_pymoo_optimizer import RealPymooOptimizer

    rng = np.random.default_rng(0)
    for n_obj in (3, 2):
        opt = RealPymooOptimizer(GenotypeSpace.contract(16), n_obj, pop_size=30,
                                 algorithm="agemoea2", seed=0)
        for _ in range(4):
            x = opt.get_x_current()
            opt.assign_fitness([rng.random(len(x)) for _ in range(n_obj)])
            opt.update()


def run_experiment(
    cfg: dict,
    *,
    resume: bool = False,
    clean_partials: bool = False,
    plan_only: bool = False,
) -> None:
    """Build all components from *cfg* dict and run the boundary test."""
    exp = load_config(cfg)
    exp = apply_modality(exp)
    if "ministral" not in exp.sut.model_id.lower():
        _disable_hub_kernels()
    if exp.optimizer.algorithm in ("agemoea2",):
        _warm_up_numba()

    data_source = ImageNetCache(dirs=exp.cache_dirs)
    exp = resolve_categories(exp, data_source.labels())

    components = init_shared_components(exp, data_source)
    seeds = prepare_pipeline_seeds(components, exp)
    if not seeds:
        logger.warning("No seeds passed filters — nothing to test.")
        return

    if resume:
        remaining = compute_resume_filter(
            default_seed_probe(exp.name),
            exp.save_dir,
            exp.name,
            seeds,
            exp.seeds.filter_indices,
            clean_partials=clean_partials,
        )
        if not remaining:
            logger.info(
                "Resume: every requested seed is already complete — nothing "
                "to do."
            )
            return
        exp = replace(exp, seeds=replace(exp.seeds, filter_indices=remaining))

    if plan_only:
        n_run = len(exp.seeds.filter_indices) or len(seeds)
        logger.info(
            "--plan-only: would run %d seed(s); skipping precompute, "
            "objectives, and the evolutionary loop.",
            n_run,
        )
        return

    crit_types = build_criteria(
        exp.modality, exp.optimizer.boundary_objective, exp.optimizer.proximity_only
    )
    logger.info(
        "modality=%s → %d objectives: %s",
        exp.modality,
        len(crit_types),
        ", ".join(c.__name__ for c in crit_types),
    )

    logger.info(f"{len(seeds)} seed(s), {exp.generations} gen x {exp.pop_size} pop")

    tester = _build_tester(
        exp, components.sut, components.image_manip, components.text_manip,
        CriterionCollection(*[c() for c in crit_types]),
    )
    tester.test(seeds)


def _build_tester(
    exp: ExperimentConfig,
    sut: VLMSUT,
    image_manip: ImageBackend,
    text_manip: TextManipulator,
    objectives: CriterionCollection,
) -> VLMBoundaryTester:
    """Wire one tester bundle. Caller owns the shared models."""
    if exp.optimizer.algorithm == "deepjanus":
        from mmb.optimizers.deepjanus import DeepJanusOptimizer
        opt_cls, alg = DeepJanusOptimizer, "nsga2"
    elif exp.optimizer.algorithm in ("mmba", "mmba_unguided"):
        from functools import partial
        from mmb.optimizers.mmba import MMBAOptimizer
        opt_cls = partial(MMBAOptimizer, guided=exp.optimizer.algorithm == "mmba",
                          eps=exp.optimizer.mmba.eps, tau=exp.optimizer.mmba.tau)
        alg = "random"
    else:
        opt_cls, alg = RealPymooOptimizer, exp.optimizer.algorithm
    optimizer = opt_cls(
        space=None,  # bound per seed
        num_objectives=objectives.num_objectives,
        pop_size=exp.pop_size,
        algorithm=alg,
        mutation_prob=exp.optimizer.mutation.prob,
        mutation_eta=exp.optimizer.mutation.eta,
        crossover_prob=exp.optimizer.crossover.prob,
        crossover_eta=exp.optimizer.crossover.eta,
        seed=exp.seed,
    )
    manipulator = VLMManipulator(image_manip, text_manip)
    return VLMBoundaryTester(
        sut=sut,
        manipulator=manipulator,
        optimizer=optimizer,
        objectives=objectives,
        config=exp,
    )


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Run a VLM boundary test from a YAML config.",
    )
    parser.add_argument(
        "config", type=Path,
        help="Path to experiment YAML config",
    )
    parser.add_argument(
        "--device",
        help="Override device (e.g. cuda, mps, cpu)",
    )
    parser.add_argument(
        "--save-dir", type=str,
        help="Override output directory for results",
    )
    parser.add_argument(
        "--seed", type=int, default=None,
        help=(
            "Override the master RNG seed (config `seed`). Makes the "
            "initial population and GA operator stream reproducible — pass "
            "the SAME seed to two runs (e.g. raw vs PMI) so scoring is the "
            "only difference. Omit to keep the config value / unseeded."
        ),
    )
    parser.add_argument(
        "--resume", action="store_true",
        help=(
            "Skip seeds whose <save_dir>/<name>_seed_<idx>_<ts>/stats.json "
            "already exists and run only the unfinished complement. Each "
            "kept seed is matched against the regenerated pool by concrete "
            "metadata (anchor/target class, levels, in-class index); a "
            "mismatch aborts to prevent silent index drift."
        ),
    )
    parser.add_argument(
        "--clean-partials", action="store_true",
        help=(
            "With --resume, rm -rf seed dirs lacking stats.json (interrupted "
            "mid-run) before launch. Destructive — opt-in only."
        ),
    )
    parser.add_argument(
        "--plan-only", action="store_true",
        help=(
            "Compute the resume filter, log the skip/run counts, then exit "
            "before any backend precompute or model work."
        ),
    )
    args = parser.parse_args()

    with open(args.config) as f:
        cfg = yaml.safe_load(f)

    if args.device:
        cfg["device"] = args.device
    if args.save_dir:
        cfg["save_dir"] = args.save_dir
    if args.seed is not None:
        cfg["seed"] = args.seed

    run_experiment(
        cfg,
        resume=args.resume,
        clean_partials=args.clean_partials,
        plan_only=args.plan_only,
    )

    os._exit(0)


if __name__ == "__main__":
    main()
