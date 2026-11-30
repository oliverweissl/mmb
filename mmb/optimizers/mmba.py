"""MMBA stage 1 (boundary testing) on the real-coded genotype.

Stage 1 treats image + question as ONE unit: guided evolution until the answer flips (m < -tau), then a bisection of
the common scale lambda of the whole genotype to the boundary pair at lambda* (weakest failing common scale, strongest
passing one below it), then guided restarts below the current strength; a smaller failure starts a new bisection.
Separating the modalities is stage 2 (mmb/pipeline/isolation.py), not part of the search.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Optional

import numpy as np
from pymoo.core.population import Population

from mmb.core import OptimizerCandidate

from .genotype import IMAGE, TEXT
from .real_pymoo_optimizer import RealPymooOptimizer

SEARCH, BISECTION, RESTART = "stage1_search", "stage1_bisection", "stage1_restart"


@dataclass
class _Line:
    """Common-scale line scale(base, lam), lam in [lo, hi]: lo passes (lam 0 is the seed), hi fails."""
    base: np.ndarray
    lo: float = 0.0
    hi: float = 1.0
    lo_m: Optional[float] = None
    hi_m: Optional[float] = None
    mus: np.ndarray = field(default_factory=lambda: np.zeros(0))


class MMBAOptimizer(RealPymooOptimizer):
    def __init__(self, *args, tau: float = 0.0, elite_frac: float = 0.34,
                 explore_frac: float = 0.2, guided: bool = True, eps: float = 1e-3,
                 restart_scale: tuple[float, float] = (0.5, 1.0), **kwargs) -> None:
        self._guided = guided  # False (ablation): the search draws fresh samples only
        kwargs["algorithm"] = "random"  # only used to draw generation 0 from the sampler
        self._tau = tau
        self._elite_frac = elite_frac
        self._explore_frac = explore_frac
        self._eps = eps
        self._restart_scale = restart_scale
        self._margin = None
        super().__init__(*args, **kwargs)

    def _init_algorithm(self) -> None:
        super()._init_algorithm()
        self._rng = np.random.default_rng(self._seed)
        self._stage = SEARCH
        self._gen = 0
        self._best = None            # (genotype, margin) of the current failure
        self._line: _Line | None = None
        self._pair = None
        self._converged = False
        self._row_stages: list[str] = []
        self._trace: list[dict] = []

    def observe_margin(self, m) -> None:
        self._margin = np.asarray(m, dtype=float)

    @property
    def stage(self) -> str:
        """Stage-1 step that produced the current population (search, bisection or restart)."""
        return self._stage

    @property
    def row_stages(self) -> list[str]:
        """Stage of each row of the current population (a bisection's last generation is topped up by restarts)."""
        return self._row_stages or [self._stage] * len(self._x_current)

    @property
    def converged(self) -> bool:
        return self._converged

    @property
    def trace(self) -> list[dict]:
        return self._trace

    @property
    def boundary_pair(self) -> dict | None:
        """Stage-1 boundary pair of the last converged bisection: on (fails) at lam*, off (passes) below it."""
        return self._pair

    def assign_fitness(self, fitness, *data) -> None:
        """Store fitness; once a failure exists, best_candidates stays the incumbent (the base class would replace it by
        the |m| Pareto set)."""
        super().assign_fitness(fitness, *data)
        if self._best is not None:
            self._set_best(*self._best)

    def _crossing(self, m: np.ndarray) -> np.ndarray:
        return m < -self._tau

    def _fresh(self, n: int) -> np.ndarray:
        if n <= 0:
            return np.zeros((0, self._n_var))
        s = self._algo_params["sampling"]
        x = s.do(self._problem, n, random_state=self._rng).get("X")
        return self._space.sanitize(np.asarray(x, dtype=float))

    def _vary(self, parents: np.ndarray, n: int) -> np.ndarray:
        """n offspring of the parent pool by the shared SBX + block-wise PM."""
        k = len(parents)
        n_mat = (n + 1) // 2
        mat = self._rng.integers(0, k, size=(n_mat, 2))
        pop = Population.new(X=np.asarray(parents, dtype=float))
        off = self._crossover_op.do(self._problem, pop, parents=mat, random_state=self._rng)
        off = self._mutation_op.do(self._problem, off, random_state=self._rng)
        return self._space.sanitize(off.get("X")[:n])

    def _guided_gen(self, x: np.ndarray | None, m: np.ndarray | None, n: int) -> np.ndarray:
        """Elite variation plus fresh samples (fresh only when unguided or without a previous population)."""
        if x is None or not self._guided:
            return self._fresh(n)
        order = np.argsort(m)
        mu = max(2, int(round(n * self._elite_frac)))
        n_fresh = int(round(n * self._explore_frac))
        return np.vstack([self._vary(x[order[:mu]], n - n_fresh), self._fresh(n_fresh)])

    def _line_points(self, n: int) -> np.ndarray:
        """Grid points inside (lo, hi): only as many as needed to bring the gap to eps in this generation."""
        L = self._line
        k = int(min(n, max(1, np.ceil((L.hi - L.lo) / self._eps) - 1)))
        L.mus = np.linspace(L.lo, L.hi, k + 2)[1:-1]
        return np.stack([self._space.scale(L.base, mu) for mu in L.mus])

    def _set_best(self, g: np.ndarray, m: float) -> None:
        self._best = (np.asarray(g, dtype=float).copy(), float(m))
        mag = float(self._space.magnitude(self._best[0]))
        self._best_candidates = [OptimizerCandidate(solution=self._best[0].copy(),
                                                    fitness=[mag] * self._num_objectives)]

    def _start_line(self) -> None:
        g, m = self._best
        self._line = _Line(base=g.copy(), hi_m=m)

    def _tell_line(self, m: np.ndarray) -> None:
        L, mus = self._line, self._line.mus
        cr = self._crossing(m)
        if cr.any():
            j = int(np.argmin(np.where(cr, mus, np.inf)))
            if mus[j] < L.hi:
                L.hi, L.hi_m = float(mus[j]), float(m[j])
        below = (~cr) & (mus < L.hi)
        if below.any():
            j = int(np.argmax(np.where(below, mus, -np.inf)))
            if mus[j] > L.lo:
                L.lo, L.lo_m = float(mus[j]), float(m[j])

    def _finish_line(self) -> None:
        L, sp = self._line, self._space
        on, off = sp.scale(L.base, L.hi), sp.scale(L.base, L.lo)
        self._set_best(on, L.hi_m if L.hi_m is not None else self._best[1])
        self._pair = {"on": on, "off": off, "on_margin": L.hi_m, "off_margin": L.lo_m, "gap": L.hi - L.lo,
                      "line": "global", "lam_on": L.hi, "lam_off": L.lo,
                      "mag_on": float(sp.magnitude(on)), "mag_off": float(sp.magnitude(off))}
        self._line = None
        self._converged = True

    def _below(self, X: np.ndarray, cap: float) -> np.ndarray:
        """Rescale rows at or above magnitude cap into [lo, hi) * cap (restart region)."""
        lo, hi = self._restart_scale
        cur = np.asarray(self._space.magnitude(X), dtype=float)
        out = X.copy()
        for i in np.flatnonzero(cur >= cap * (1.0 - self._eps)):
            target = cap * self._rng.uniform(lo, hi) * (1.0 - 2 * self._eps)
            out[i] = self._space.scale(X[i], target / max(cur[i], 1e-12))
        return self._space.sanitize(out)

    def _restart_gen(self, x: np.ndarray | None, m: np.ndarray | None, n: int) -> np.ndarray:
        """Guided restart generation below the current failure's magnitude (fresh draws when x is None)."""
        return self._below(self._guided_gen(x, m, n), float(self._space.magnitude(self._best[0])))

    def _take_weaker(self, x: np.ndarray, m: np.ndarray, rec: dict) -> None:
        """Start a new bisection from the weakest failure in x (any failure in the search, else only one weaker than
        the current failure)."""
        cr = self._crossing(m)
        if not cr.any():
            return
        mag = np.asarray(self._space.magnitude(x), dtype=float)
        if self._best is None:
            cand = np.flatnonzero(cr)
        else:
            cand = np.flatnonzero(cr & (mag < float(self._space.magnitude(self._best[0])) * (1.0 - self._eps)))
        if cand.size:
            i = min(cand, key=lambda k: (mag[k], -m[k]))
            self._set_best(x[i], m[i])
            self._converged = False
            self._start_line()
            rec["new_failure"] = True

    def update(self) -> None:
        x = self._x_current
        m = self._margin if self._margin is not None else np.asarray(self._fitness[0], dtype=float)
        cr = self._crossing(m)
        rec = {"gen": self._gen, "stage": self._stage, "n_cross": int(cr.sum()),
               "min_margin": float(m.min()), "median_margin": float(np.median(m))}
        n = self._pop_size
        rx, rm = None, None                       # restart rows evaluated this generation
        if self._stage == BISECTION:
            k = len(self._line.mus)
            rec.update(lo_before=self._line.lo, hi_before=self._line.hi, n_line=k)
            self._tell_line(m[:k])
            rec.update(lo=self._line.lo, hi=self._line.hi)
            if self._line.hi - self._line.lo <= self._eps:
                self._finish_line()
            if k < len(x):                        # top-up restart rows (the line finished this generation)
                rx, rm = x[k:], m[k:]
                self._take_weaker(rx, rm, rec)
        else:
            if self._stage == RESTART:
                rx, rm = x, m
            self._take_weaker(x, m, rec)
        self._row_stages = []
        if self._line is not None:
            self._stage = BISECTION
            nxt = self._line_points(n)
            self._row_stages = [BISECTION] * len(nxt)
            if len(nxt) < n:                      # last bisection step: the rest of the generation restarts
                nxt = np.vstack([nxt, self._restart_gen(rx, rm, n - len(nxt))])
                self._row_stages += [RESTART] * (n - len(self._row_stages))
        elif self._best is None:
            nxt = self._guided_gen(x, m, n)
        else:
            self._stage = RESTART
            nxt = self._restart_gen(rx, rm, n)
        if self._best is not None:
            g = self._best[0]
            rec.update(mag=float(self._space.magnitude(g)),
                       mag_image=float(self._space.block_magnitude(g, IMAGE)),
                       mag_text=float(self._space.block_magnitude(g, TEXT)),
                       pair_gap=None if self._pair is None else float(self._pair["gap"]))
        self._trace.append(rec)
        self._gen += 1
        self._x_current = self._space.sanitize(nxt)
        self._margin = None
