"""Cross-SUT transfer of crossing inputs: does a crossing found on SUT A also flip SUT B?

Input: the replay CSV (one row per crossing input per destination SUT) with columns
run_dir, src_sut, dst_sut, task, g_dst, flipped_on_dst (bool: the input, scored on dst against dst's own
anchor, has the opposite sign). Optional columns arm / rng_seed / cell_id are used when present; otherwise
arm is joined from a collect.py CSV via run_dir (--results).

Output (via mmb.analysis.export or the CLI): transfer matrix (rows = source SUT, columns =
destination SUT) of the share of crossings that flip the destination, with Wilson 95% intervals, pooled over
tasks and per task; the diagonal (src == dst), when present, is the single-item re-verification rate.
Macros ETransfer{Count,N,Share,Ci}{Src}{Dst}{Task} and the mean off-diagonal share.
"""
from __future__ import annotations

from pathlib import Path

import pandas as pd

from mmb.analysis import stats as st

REQUIRED = ("run_dir", "src_sut", "dst_sut", "task", "flipped_on_dst")


def load_transfer(paths, results: Path | None = None, arm: str | None = None) -> pd.DataFrame:
    df = pd.concat([pd.read_csv(p) for p in paths], ignore_index=True)
    miss = [c for c in REQUIRED if c not in df]
    if miss:
        raise ValueError(f"transfer CSV lacks columns {miss}")
    df["flipped_on_dst"] = df["flipped_on_dst"].astype(str).str.lower().isin(("true", "1", "1.0"))
    if "arm" not in df and results is not None:
        res = pd.read_csv(results)[["run_dir", "arm"]].drop_duplicates("run_dir")
        df = df.merge(res, on="run_dir", how="left")
    if arm is not None:
        if "arm" not in df:
            raise ValueError("no arm column and no --results to join it from")
        df = df[df["arm"] == arm]
    return df.drop_duplicates(["run_dir", "dst_sut"]).reset_index(drop=True)


def matrix_rows(df: pd.DataFrame) -> list[dict]:
    """Wilson shares per (src, dst, task) for task in {'All', each task}."""
    rows = []
    tasks = ["All"] + sorted(set(df["task"]))
    for task in tasks:
        d = df if task == "All" else df[df["task"] == task]
        for (src, dst), g in d.groupby(["src_sut", "dst_sut"], sort=True):
            k, n = int(g["flipped_on_dst"].sum()), len(g)
            lo, hi = st.wilson(k, n)
            rows.append(dict(src=src, dst=dst, task=task, k=k, n=n, share=k / n, lo=lo, hi=hi))
    return rows


def mean_off_diagonal(rows: list[dict], task: str = "All") -> tuple[float, int]:
    """Pooled share over src != dst cells (sum of flips over sum of crossings) and its denominator."""
    r = [x for x in rows if x["task"] == task and x["src"] != x["dst"]]
    n = sum(x["n"] for x in r)
    return (sum(x["k"] for x in r) / n if n else float("nan")), n
