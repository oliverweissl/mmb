"""The question of a stage-2 witness, as it was scored.

stage2_isolation.json bisections[text].on.text is rendered again after the scoring (mmb/pipeline/tester.py), and in 4 of
the 528 question witnesses of RQ1 that second rendering gave the passing question instead of the failing one (POPE,
InternVL seeds 19, 53 and Qwen seeds 136, 190; also in 2 passing sides, InternVL seed 97 and Qwen seed 121; margins, classes and genotypes are not affected). The canonical trace holds
the question that was scored next to its margin, so every analysis takes the witness question from there.

  PYTHONPATH=. python analysis/witness_text.py [runs/RQ1_RANDOM]   # compares every stored question with the scored one
"""
from __future__ import annotations

import glob
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path("runs/RQ1")
TOL = 1e-3


def _bisection(run: Path, part: str) -> dict | None:
    s2 = json.loads((run / "stage2_isolation.json").read_text())
    return next((b for b in s2["bisections"] if b["part"] == part), None)


def scored_witness(run, part: str, side: str = "on") -> pd.Series:
    """Row of the canonical trace for the witness of part ("image" / "text"): side "on" fails, "off" passes."""
    run = Path(run)
    b = _bisection(run, part)
    t = pd.read_parquet(run / "canonical_trace.parquet")
    w = t[t.stage == f"stage2_bisect_{part}_{b['other']}_witness"]
    assert len(w) == 2, (run, part, len(w))
    r = w.iloc[0 if side == "on" else 1]
    assert abs(float(r.g) - float(b[side]["g"])) <= TOL, (run, part, side)
    assert np.allclose(np.asarray(r.genotype, float), np.asarray(b[side]["genotype"], float)), (run, part, side)
    return r


def witness_question(run, part: str = "text", side: str = "on") -> str:
    """The question scored in the witness of part."""
    return scored_witness(run, part, side).decoded_text


def failing_question(run) -> str:
    """The question of the failing input x-, as scored in stage 2 (third row of stage2_classify). In RQ1 it always equals
    stage1_boundary_pair.json on.text; in RQ1_RANDOM that stored text is wrong for 3 of 606 failures."""
    t = pd.read_parquet(Path(run) / "canonical_trace.parquet")
    return t[t.stage == "stage2_classify"].decoded_text.iloc[2]


def check() -> None:
    rows = []
    for p in sorted(glob.glob(str(ROOT / "runs" / "*" / "*" / "*" / "stage2_isolation.json"))):
        run = Path(p).parent
        s2, bp = json.loads(Path(p).read_text()), json.loads((run / "stage1_boundary_pair.json").read_text())
        t = pd.read_parquet(run / "canonical_trace.parquet")
        cl = t[t.stage == "stage2_classify"].decoded_text.tolist()
        add = lambda what, stored, scored: rows.append(dict(run=str(run), what=what, stored=stored, scored=scored))  # noqa: E731,B023
        for k, q in zip(("img", "txt", "both"), cl):
            add(f"stage-2 question_{k}", s2[f"question_{k}"], q)
        add("x- question", bp["on"]["text"], cl[2])
        add("image part alone has the seed question", s2["seed_question"], cl[0])
        s1 = t[t.stage == "stage1_confirm"]
        for side in ("on", "off"):
            m = [q for q, g in zip(s1.decoded_text, s1.genotype)
                 if np.allclose(np.asarray(g, float), np.asarray(bp[side]["genotype"], float))]
            if m:
                add(f"x{'-' if side == 'on' else '+'} question (stage-1 confirmation)", bp[side]["text"], m[-1])
        for b in s2["bisections"]:
            for side in ("on", "off"):
                add(f"{b['part']} witness, {'failing' if side == 'on' else 'passing'} side", b[side]["text"],
                    witness_question(run, b["part"], side))
    d = pd.DataFrame(rows)
    d["mismatch"] = d.stored != d.scored
    print(d.groupby("what").mismatch.agg(["size", "sum"]).rename(columns={"size": "checked", "sum": "mismatches"}).to_string())
    for r in d[d.mismatch].itertuples():
        print(f"\n{Path(r.run).name}  {r.what}\n  stored {r.stored!r}\n  scored {r.scored!r}")


if __name__ == "__main__":
    if len(sys.argv) > 1:
        ROOT = Path(sys.argv[1])
    check()
