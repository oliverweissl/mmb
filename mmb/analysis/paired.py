"""Paired comparisons with cell-cluster bootstrap, per-stratum tests and a mixed model."""
from __future__ import annotations

import logging

import numpy as np
import pandas as pd

from mmb.analysis import stats as st

logger = logging.getLogger(__name__)

METRICS = {
    "crossed": ("crossed", "binary", None, +1),
    "first_cross_eval": ("first_cross_eval", "num", None, -1),
    "floor": ("floor_nats", "num", "log10", -1),
    "magnitude": ("magnitude", "num", "log10", -1),          # smallest in-budget crossing (L2 of the block magnitudes)
    "mag_image": ("mag_image", "num", None, -1),
    "mag_text": ("mag_text", "num", None, -1),
    "text_d": ("min_text_d", "num", None, -1),
    "min_eval_idx": ("min_eval_idx", "num", None, -1),      # calls to the smallest crossing
    "wall": ("wall_s", "num", None, -1),
}
CROSS_ONLY = ("magnitude", "mag_image", "mag_text", "text_d", "min_eval_idx")
CLUSTER = "cluster_id"


def _truthy(s: pd.Series) -> pd.Series:
    return s.astype(str).str.lower().isin(("true", "1", "1.0"))


def _values(s: pd.Series, kind: str, transform: str | None) -> np.ndarray:
    v = s.astype(float).to_numpy()
    if transform == "log10":
        v = np.log10(np.clip(v, 1e-300, None))
    return v


def pair_frame(df: pd.DataFrame, ref: str, arm: str, metric: str) -> pd.DataFrame:
    """Matched pairs for one metric: cell, cluster, ref value, arm value (NaN pairs dropped)."""
    col, kind, tr, _ = METRICS[metric]
    if col not in df:
        return pd.DataFrame(columns=["cell_id", "cluster", "ref", "arm"])
    keys = st.PAIR_KEYS
    parts = []
    for name, a in (("ref", ref), ("arm", arm)):
        s = df.loc[df["arm"] == a]
        if metric in CROSS_ONLY:
            ok = _truthy(s["min_within_budget"]) if "min_within_budget" in s else s["crossed"].astype(bool)
            s = s.assign(**{col: pd.to_numeric(s[col], errors="coerce").where(ok)})
        if s.duplicated(keys).any():
            raise ValueError(f"arm {a!r} has several runs per (cell_id, rng_seed)")
        cl = s[CLUSTER] if CLUSTER in s else s["cell_id"]
        parts.append(pd.DataFrame({**{k: s[k].to_numpy() for k in keys}, "cluster": cl.to_numpy(),
                                   name: _values(s[col], kind, tr)}))
    m = parts[0].merge(parts[1].drop(columns="cluster"), on=keys, how="inner")
    return m.dropna(subset=["ref", "arm"]).reset_index(drop=True)


