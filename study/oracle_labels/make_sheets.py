"""Sheets for the hand check of the question-validity oracle (analysis/oracles.py question_norm, rule qn_fail_ok).

Population: POPE failures of both searches (MMBA runs/RQ1, random sampling runs/RQ1_RANDOM) in the RQ3 base (the image
oracle judges the seed correctly) whose failing question differs from the seed question, taken with their verdicts from
runs/RQ1_RANDOM/analysis/validity_inputs.csv (analysis/random_validity.py). Questions the paper shows, now or in an
earlier build, are left out (SHOWN), because a labeller may remember their method and verdict.

Design: 12 strata = 2 methods x 3 models x 2 oracle verdicts, PER failures each. The strata are visited in random order;
in a stratum, failures are drawn uniformly among those whose changed question is not on the sheet yet. "On the sheet" is
decided on what a reader sees (invisible characters dropped, look-alikes mapped), so no two rows look the same.
Weights: the same question often occurs in several failures, so a frequent question is drawn more easily. The inclusion
probability pi of every question in its stratum is estimated by repeating the whole draw SIMS times; the weight is
(failures of the stratum with this question) / pi, scaled so that the weights of a stratum sum to its number of failures.
Weighted shares therefore refer to the original mix of failures, unweighted ones to the balanced sheet.

Each labeller gets the same pairs in an own random order. An order is redrawn while the position on the sheet correlates
with method or verdict (|r| >= 0.1), so that practice or fatigue cannot look like a difference between them. A sheet holds only number, both questions, an empty label and
an empty comment, with the characters as the model received them. Everything else is in KEY_do_not_open_before_labelling/.
Existing sheets are never overwritten; --check rebuilds the draw and compares it with the key.

  PYTHONPATH=. taskset -c 0-3,8-31 python study/oracle_labels/make_sheets.py [--check]
"""
from __future__ import annotations

import csv
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, "analysis")

SEED = 20261225
PER = 4
SIMS = 20000
HERE = Path("study/oracle_labels")
KEYDIR = HERE / "KEY_do_not_open_before_labelling"
SHEETS = [HERE / "sheets" / f"sheet_labeller{k}.csv" for k in (1, 2)]
INSTRUCTION = ("Does the changed question still ask the same thing as the original, so that the correct answer stays the "
               "same? Typos are fine if the meaning is clear.")
HEADER = ["number", "original question", "changed question", "label (same / different)", "comment"]
SHOWN = ["Is there a ten nis racket in the im age?", "Is there a act in the picture on the image?",   # Example Results
         "Is there a backp ack in the image?", "Is there " + chr(0x430) + " cup in the image?",        # first figure
         "Is there a di ning table in the image?", "Is there a peison in the igage on the picture?",   # earlier build
         "Is there an bea r in the image?"]


def population() -> tuple[pd.DataFrame, dict]:
    from oracles import ZERO_WIDTH, confusables
    conf = confusables()
    B = lambda s: s.astype(str).str.lower() == "true"
    d = pd.read_csv("runs/RQ1_RANDOM/analysis/validity_inputs.csv", keep_default_na=False)
    d = d[(d.task == "pope") & B(d.img_seed_top1)].sort_values("run")
    info = {"failures_in_base": d.groupby("arm").size().to_dict()}
    info["question_unchanged"] = d[d.q_fail == d.q_seed].groupby("arm").size().to_dict()
    d = d[d.q_fail != d.q_seed].copy()
    d["visible"] = ["".join(conf.get(c, c) for c in q if c not in ZERO_WIDTH) for q in d.q_fail]
    shown = d.q_fail.isin(SHOWN)
    info["shown_in_paper_left_out"] = {a: int(shown[d.arm == a].sum()) for a in ("mmba", "random")}
    info["shown_questions_found"] = int(d.q_fail[shown].nunique())
    d = d[~shown].reset_index(drop=True)
    for c in ("qn_fail_ok", "qn_fail_ok_lenient", "qn_fail_ok3"):
        d[c] = B(d[c])
    d["stratum"] = d.arm + "/" + d.sut + "/" + np.where(d.qn_fail_ok, "valid", "invalid")
    info["strata"] = d.groupby("stratum").size().to_dict()
    info["distinct_questions"] = int(d.q_fail.nunique())
    return d, info


def draw(rng, strata: list[tuple[np.ndarray, np.ndarray]]) -> list[np.ndarray]:
    """Row numbers drawn per stratum; strata = (rows, visible-question code of each row)."""
    used, out = set(), [None] * len(strata)
    for s in rng.permutation(len(strata)):
        rows, vis = strata[s]
        got = []
        for j in rng.permutation(len(rows)):      # uniform order = successive uniform draws with rejection
            if vis[j] not in used:
                used.add(vis[j])
                got.append(rows[j])
                if len(got) == PER:
                    break
        assert len(got) == PER
        out[s] = np.array(got)
    return out


def order(rng, k: pd.DataFrame) -> np.ndarray:
    """Random order, redrawn while the position correlates with method or verdict (|r| >= 0.1)."""
    while True:
        n = rng.permutation(len(k)) + 1
        if all(abs(np.corrcoef(n, v)[0, 1]) < 0.1 for v in (k.arm == "mmba", k.qn_fail_ok)):
            return n


def build() -> tuple[pd.DataFrame, dict]:
    d, info = population()
    vis = pd.factorize(d.visible)[0]
    names = sorted(d.stratum.unique())
    strata = [((d.stratum == s).to_numpy().nonzero()[0], vis[(d.stratum == s).to_numpy()]) for s in names]
    picked = np.concatenate(draw(np.random.default_rng(SEED), strata))

    q = pd.factorize(d.stratum + "|" + d.q_fail)[0]           # question within its stratum
    hits, rng = np.zeros(q.max() + 1), np.random.default_rng(SEED + 1)
    for _ in range(SIMS):
        hits[q[np.concatenate(draw(rng, strata))]] += 1
    pi, count = hits / SIMS, np.bincount(q)
    k = d.loc[picked].copy()
    k["failures_with_question"], k["inclusion_prob"] = count[q[picked]], pi[q[picked]]
    w = k.failures_with_question / k.inclusion_prob
    k["weight"] = w * k.stratum.map(info["strata"]) / w.groupby(k.stratum).transform("sum")
    k["looks_identical"] = k.visible == k.q_seed
    k = k.reset_index(drop=True)
    for i in (1, 2):
        k[f"number_labeller{i}"] = order(np.random.default_rng(SEED + 1 + i), k)
    k = k.rename(columns=dict(arm="method", sut="model", qn_fail_ok="oracle", qn_fail_ok_lenient="oracle_lenient",
                              qn_fail_ok3="oracle_typo3"))
    k = k[["number_labeller1", "number_labeller2", "method", "model", "item", "run", "q_seed", "q_fail", "oracle",
           "oracle_lenient", "oracle_typo3", "looks_identical", "failures_with_question", "inclusion_prob", "weight"]]
    return k.sort_values("number_labeller1").reset_index(drop=True), info | dict(seed=SEED, per_stratum=PER, sims=SIMS)


def main() -> None:
    k, info = build()
    assert k.q_fail.is_unique and (k.q_fail != k.q_seed).all()
    if "--check" in sys.argv:
        pd.testing.assert_frame_equal(pd.read_csv(KEYDIR / "key.csv"), k, check_dtype=False, rtol=1e-9)
        print("the draw reproduces the key")
        return
    if any(p.exists() for p in SHEETS + [KEYDIR / "key.csv"]):
        sys.exit("sheets or key exist already: not overwriting (they may hold labels)")
    KEYDIR.mkdir(parents=True, exist_ok=True)
    k.to_csv(KEYDIR / "key.csv", index=False)
    (KEYDIR / "design.json").write_text(json.dumps(info, indent=1) + "\n")
    for i, p in enumerate(SHEETS, 1):
        p.parent.mkdir(exist_ok=True)
        with p.open("w", encoding="utf-8-sig", newline="") as f:      # BOM: LibreOffice then proposes UTF-8
            w = csv.writer(f)
            w.writerow([INSTRUCTION])
            w.writerow(HEADER)
            for r in k.sort_values(f"number_labeller{i}").itertuples():
                w.writerow([getattr(r, f"number_labeller{i}"), r.q_seed, r.q_fail, "", ""])
    print(json.dumps(info, indent=1))      # design only: no question is printed next to its method or verdict


if __name__ == "__main__":
    main()
