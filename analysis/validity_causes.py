"""Why invalid POPE questions are invalid, and transfer split by what the question witness does to the queried object.

DEFINITIONS (one set, used for every number below)
  Readable question: look-alike characters mapped back to Latin, zero-width characters removed (rq2.readable); split words
    are NOT rejoined, because a split is part of the wording.
  Normalized question: the question oracle's normalization (oracles.py question_norm, column qn_*): readable, lowercased,
    punctuation dropped, and a word split by one inserted space rejoined.
  One typo: optimal string alignment distance (rq2.osa, a swapped letter pair counts once) <= 1 for 3-letter words,
    <= 2 for words of 4+ letters, exact for shorter words (the tolerance of the oracle's one-typo rule).
  Queried object (protect[0]) of a question:
    intact             = present as a word in the readable question;
    misspelled/split   = not present in the readable question, but every object word is within one typo of some word of
                         the normalized question (covers splits "ten nis", misspellings "handbug", transpositions "cra");
    replaced           = some object word has no word of the normalized question within one typo.
  Reworded: the normalized question is not word-aligned with the seed (different number of words), or a word other than
    the object differs from the seed word at its position beyond one typo (word order "Is there"->"There is",
    prepositions "in"->"on", "a"->"an"). This is examples._object_check's "other words changed"; "image" counts as an
    other word.
  Valid question: the question oracle's DEFAULT rule (qn_fail_ok). Typo-only question: qn_fail_ortho (word-aligned,
    every word within the oracle's orthographic tolerance); the paper's "other questions" are the non-typo ones.
  Transfer: analysis/transfer.py per_failure (the failing input flips at least one of the two other models).
POPULATIONS
  (1) Validity (RQ3): POPE failures in the RQ3 base (seed judged correct by the image oracle), failing question x^-;
      main population = question-invalid non-typo questions (the paper's sentence), also all question-invalid.
  (2) Transfer (RQ2): all POPE failures with a question witness (text-driven and joint), as the RQ2 transfer figure.

RECONCILIATION with the earlier numbers (C1 2026-12-23, and this file's first version 7d58754)
  - C1 transfer 58.5% vs 23.7% (124/212 vs 33/139): object judged on the NORMALIZED witness, so a pure split or look-alike
    ("ten nis") counts as intact (81 witnesses move from misspelled/split to intact). Under the definitions above:
    48% vs 28%, and 48% vs 26% since the witness questions are read from the canonical trace (witness_text.py).
  - C1 validity 74% "other words changed at all" (151/204) = reworded here, irrespective of the object (identical).
  - C1 validity 56% (114/204): object misspelled on the normalized question AND reworded; pure splits count as intact,
    so it is lower than the misspelled/split-and-reworded share here (124/204 = 61%).
  - 7d58754's 72% (149/207): reworded with object AND "image" within one typo (object intact included), over all
    question-invalid questions, and "image" not counted as an other word. Superseded by the split below.
  - 7d58754's 1% (object or "image" replaced) = replaced here (2/204), unchanged.

  PYTHONPATH=. python analysis/validity_causes.py
"""
from __future__ import annotations

import json
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, "analysis")
import examples  # noqa: E402
import review3  # noqa: E402
import transfer  # noqa: E402
from oracles import words_of  # noqa: E402
from rq1 import OUT, wilson  # noqa: E402
from rq2 import osa, readable  # noqa: E402

SUTS = ("qwen", "internvl", "ministral")


def B(s: pd.Series) -> pd.Series:
    return s.astype(str).str.lower().eq("true")


def tol(a: str, b: str) -> bool:
    """Within one typo (the tolerance of the oracle's one-typo rule)."""
    return a == b or (len(a) >= 4 and osa(a, b) <= 2) or (len(a) == 3 and len(b) == 3 and osa(a, b) <= 1)


def pct(m) -> str:
    m = np.asarray(m, bool)
    if not len(m):
        return "--"
    k, n = int(m.sum()), len(m)
    lo, hi = wilson(k, n)
    return f"{100 * k / n:.0f}% [{100 * lo:.0f}, {100 * hi:.0f}] ({k}/{n})"


def object_state(q: str, qn: str, protect: str) -> str:
    """intact / misspelled_split / replaced (see the module docstring)."""
    obj = json.loads(protect)[0].lower()
    if f" {obj} " in " " + " ".join(words_of(readable(q).lower())) + " ":
        return "intact"
    nw = qn.split()
    return "misspelled_split" if all(any(tol(w, x) for x in nw) for w in obj.split()) else "replaced"


def reworded(q0: str, qn: str, protect: str) -> bool:
    return examples._object_check(q0, qn, protect)[1]


def validity(o: pd.DataFrame, base: set) -> None:
    d = o[(o.task == "pope") & o.run.isin(base)].copy()
    d["obj"] = [object_state(q, qn, p) for q, qn, p in zip(d.q_fail, d.qn_fail, d.protect)]
    d["rew"] = [reworded(q0, qn, p) for q0, qn, p in zip(d.q_seed, d.qn_fail, d.protect)]
    inv = ~B(d.qn_fail_ok)
    for name, g in (("question-invalid non-typo questions (main)", d[inv & ~B(d.qn_fail_ortho)]),
                    ("all question-invalid questions", d[inv])):
        print(f"=== (1) POPE, RQ3 base ({len(d)} failures): {name}, n = {len(g)}")
        ms, it, rp = g.obj == "misspelled_split", g.obj == "intact", g.obj == "replaced"
        print(f"  object misspelled/split AND reworded:      {pct(ms & g.rew)}")
        print(f"  object intact AND reworded:                {pct(it & g.rew)}")
        print(f"  object misspelled/split, NOT reworded:     {pct(ms & ~g.rew)}  "
              f"(valid under the one-typo rule: {pct(B(g[ms & ~g.rew].qn_fail_ok3))})")
        print(f"  object intact, NOT reworded:               {pct(it & ~g.rew)}")
        print(f"  object replaced:                           {pct(rp)}")
        print(f"  reworded at all:                           {pct(g.rew)};  object misspelled/split at all: {pct(ms)}")
        print(f"  oracle mechanism: exact protected-word check failed {pct(~B(g.qn_fail_key))}, NLI entailment < 0.5 "
              f"{pct(g.qn_fail_ent < 0.5)}")
        print("  per model, misspelled/split AND reworded: " + ", ".join(f"{s} {pct((ms & g.rew)[g.sut == s])}" for s in SUTS))
    no = d[~B(d.qn_fail_ortho)]
    print("  non-typo questions that stay valid (default rule): " + ", ".join(f"{s} {pct(B(no.qn_fail_ok)[no.sut == s])}" for s in SUTS))


def transfer_split(o: pd.DataFrame) -> None:
    w = o[(o.task == "pope") & o.q_wit.notna()].copy()
    w["obj"] = [object_state(q, qn, p) for q, qn, p in zip(w.q_wit, w.qn_wit, w.protect)]
    w = w.merge(transfer.per_failure()[["run", "tau"]], on="run")
    print(f"\n=== (2) POPE failures with a question witness (all failures): n = {len(w)} {w.cls.value_counts().to_dict()}")
    for s in ("misspelled_split", "intact", "replaced"):
        print(f"  witness object {s:17s}: share {pct(w.obj == s)}, transfer {pct(w.tau[w.obj == s])}")
    for c in ("text", "joint"):
        x = w[w.cls == c]
        print(f"  {c:5s}: transfer misspelled/split {pct(x.tau[x.obj == 'misspelled_split'])} vs intact {pct(x.tau[x.obj == 'intact'])}")


def main() -> None:
    t = review3.table()
    o = pd.read_csv(OUT / "oracles.csv")
    validity(o, set(t[B(t.base)].run))
    transfer_split(o)


if __name__ == "__main__":
    main()
