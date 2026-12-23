"""Why invalid POPE questions are invalid, and transfer split by what the question witness does to the queried object.

(1) Rejection causes of the POPE failing questions that the question oracle rejects (default rule qn_fail_ok False; RQ3
base: failures whose seed the image oracle judges correct). On the normalized question (oracles.py question_norm:
look-alikes mapped back, zero-width dropped, split words rejoined) with the one-typo tolerance of the oracle's
one-typo rule (osa <= 1 for 3-letter words, <= 2 for longer words, shorter words exact):
  - object or "image" changed beyond one typo;
  - object and "image" within one typo, but the question is reworded (not word-aligned with the seed, or a non-protected
    word changed beyond the tolerance: swapped word order, changed preposition, inserted words);
  - within one typo and not reworded (3-letter typos such as "cae" for "car" that the default rule does not tolerate).
  Also the oracle's own mechanism: protected-word check (exact) failed vs NLI entailment < 0.5.
(2) Transfer (analysis/transfer.py per_failure: the failing input flips at least one other model) of POPE failures with
a question witness, split by the queried object in the readable witness: intact (literally present) vs misspelled or
split (absent literally, within one typo after normalization) vs changed beyond one typo; and by rq2.key_words_intact
(object AND "image" literally present, the definition behind the paper's earlier 47% vs 25%).
All shares in % with Wilson 95% CIs (k/n).

  PYTHONPATH=. python analysis/validity_causes.py
"""
from __future__ import annotations

import json
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, "analysis")
import review3  # noqa: E402
import transfer  # noqa: E402
from oracles import words_of  # noqa: E402
from rq1 import OUT, wilson  # noqa: E402
from rq2 import osa, readable  # noqa: E402

SUTS = ("qwen", "internvl", "ministral")


def B(s: pd.Series) -> pd.Series:
    return s.astype(str).str.lower().eq("true")


def tol(a: str, b: str) -> bool:
    """Within the one-typo tolerance of the oracle's one-typo rule."""
    return a == b or (len(a) >= 4 and osa(a, b) <= 2) or (len(a) == 3 and len(b) == 3 and osa(a, b) <= 1)


def pct(m) -> str:
    m = np.asarray(m, bool)
    if not len(m):
        return "--"
    k, n = int(m.sum()), len(m)
    lo, hi = wilson(k, n)
    return f"{100 * k / n:.0f}% [{100 * lo:.0f}, {100 * hi:.0f}] ({k}/{n})"


def classify(q0: str, qn: str, protect: str) -> tuple[bool, bool, bool, bool]:
    """(object beyond one typo, "image" beyond one typo, reworded, word-aligned) of a normalized question vs its seed."""
    sw, nw = [w.lower() for w in words_of(q0)], qn.split()
    prot = [p.lower() for p in json.loads(protect)]
    obj, img = prot[0].split(), [w for p in prot[1:] for w in p.split()]
    ob = any(not any(tol(w, x) for x in nw) for w in obj)
    ib = any(not any(tol(w, x) for x in nw) for w in img)
    aligned = len(sw) == len(nw)
    pw = set(obj + img)
    reworded = (not aligned) or any(a not in pw and not tol(a, b) for a, b in zip(sw, nw))
    return ob, ib, reworded, aligned


def literal(q: str, word: str) -> bool:
    return f" {word.lower()} " in " " + " ".join(words_of(readable(q).lower())) + " "


def causes(o: pd.DataFrame, base: set) -> None:
    d = o[(o.task == "pope") & o.run.isin(base)].copy()
    d[["ob", "ib", "rew", "aligned"]] = [classify(a, b, p) for a, b, p in zip(d.q_seed, d.qn_fail, d.protect)]
    g = d[~B(d.qn_fail_ok)]
    pb = g.ob | g.ib
    print(f"=== (1) POPE failures in the RQ3 base: {len(d)}; question-invalid (default rule): {len(g)}")
    print(f"  object or 'image' changed beyond one typo:            {pct(pb)}  (object {pct(g.ob)})")
    print(f"  within one typo, question reworded:                   {pct(~pb & g.rew)}")
    print(f"    not word-aligned (inserted/dropped words):           {pct(~pb & ~g.aligned)}")
    print(f"    aligned, another word changed (order, preposition):  {pct(~pb & g.aligned & g.rew)}")
    print(f"    of the reworded: pass the one-typo rule {pct(B(g[~pb & g.rew].qn_fail_ok3))}, "
          f"NLI entailment >= 0.5 {pct(g[~pb & g.rew].qn_fail_ent >= 0.5)}")
    r = g[~pb & ~g.rew]
    print(f"  within one typo, not reworded (3-letter typos):       {pct(~pb & ~g.rew)}; "
          f"valid under the one-typo rule {pct(B(r.qn_fail_ok3))}")
    print(f"  oracle mechanism: protected-word check failed {pct(~B(g.qn_fail_key))}, NLI < 0.5 {pct(g.qn_fail_ent < 0.5)}, "
          f"word check only (NLI >= 0.5) {pct(~B(g.qn_fail_key) & (g.qn_fail_ent >= 0.5))}")
    print("  per model, reworded share: " + ", ".join(f"{s} {pct((~pb & g.rew)[g.sut == s])}" for s in SUTS))
    no = d[~B(d.qn_fail_ortho)]
    print("  non-typo questions that stay valid (default rule): " + ", ".join(f"{s} {pct(B(no.qn_fail_ok)[no.sut == s])}" for s in SUTS))


def transfer_split(o: pd.DataFrame) -> None:
    w = o[(o.task == "pope") & o.q_wit.notna()].copy()
    w["obj_lit"] = [literal(q, json.loads(p)[0]) for q, p in zip(w.q_wit, w.protect)]
    w["obj_beyond"] = [classify(a, b, p)[0] for a, b, p in zip(w.q_seed, w.qn_wit, w.protect)]
    w["key"] = B(w.q_wit_key)
    w = w.merge(transfer.per_failure()[["run", "tau"]], on="run")
    mis = ~w.obj_lit & ~w.obj_beyond
    print(f"\n=== (2) POPE failures with a question witness: {len(w)} ({w.cls.value_counts().to_dict()})")
    print(f"  object not literally present: {pct(~w.obj_lit)}; of these within one typo (misspelled or split): "
          f"{pct(~w.obj_beyond[~w.obj_lit])}; object changed beyond one typo: {pct(w.obj_beyond)}")
    print(f"  key words (object AND 'image') not literally present: {pct(~w.key)}; only 'image' broken: {pct(~w.key & w.obj_lit)}")
    print(f"  transfer, object misspelled or split: {pct(w.tau[mis])}")
    print(f"  transfer, object intact:              {pct(w.tau[w.obj_lit])}")
    print(f"  transfer, object beyond one typo:     {pct(w.tau[w.obj_beyond])}")
    print(f"  transfer by key words (earlier definition): broken {pct(w.tau[~w.key])}, intact {pct(w.tau[w.key])}")
    for c in ("text", "joint"):
        x = w[w.cls == c]
        print(f"  {c}: object misspelled/split {pct((~x.obj_lit & ~x.obj_beyond))}; transfer misspelled/split "
              f"{pct(x.tau[~x.obj_lit & ~x.obj_beyond])} vs intact {pct(x.tau[x.obj_lit])}")


def main() -> None:
    t = review3.table()
    base = set(t[B(t.base)].run)
    o = pd.read_csv(OUT / "oracles.csv")
    causes(o, base)
    transfer_split(o)


if __name__ == "__main__":
    main()
