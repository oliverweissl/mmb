"""Reference for the RQ0 question realism: chrF++ of human rephrasings of VQA questions against their original.

Data: VQA-Rephrasings (Shah et al., CVPR 2019, CC BY 4.0), the public tarball of the project page
https://facebookresearch.github.io/VQA-Rephrasings/assets/data/vqa_rephrasings.tar.gz, extracted to
runs/VQA_REPHRASINGS/raw/compressed/ (questions file only). The file lists the 40,504 VQA v2 val originals and their
human rephrasings; a rephrasing carries 'rephrasing_of' = question_id of its original.

Metric: the RQ0 realism metric of the text channel, reused from study/rq0/rq0.py: chrf(skeleton(rephrasing), original)
(sacrebleu CHRF(word_order=2), i.e. chrF++, sentence level, in [0, 1]; skeleton = NFKC, homoglyphs back to Latin,
zero-width characters dropped, as for the manipulated questions).

The dataset is untrusted input: run with python -I (no cwd / PYTHONPATH on sys.path); the repo root is added explicitly.
  /home/oliver/gardens/mmb/.venv/bin/python -I analysis/rephrasings.py
  -> runs/VQA_REPHRASINGS/rephrasings.csv (one row per rephrasing) and a printed summary (n, median, 5th percentile)
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from study.rq0.rq0 import chrf, skeleton  # noqa: E402

D = ROOT / "runs" / "VQA_REPHRASINGS"
QFILE = D / "raw" / "compressed" / "v2_OpenEnded_mscoco_valrep2014_humans_og_questions.json"


def main() -> None:
    qs = json.loads(QFILE.read_text())["questions"]
    orig = {q["question_id"]: q["question"] for q in qs if "rephrasing_of" not in q}
    reph = [q for q in qs if "rephrasing_of" in q]
    missing = sum(q["rephrasing_of"] not in orig for q in reph)
    rows = [dict(question_id=q["question_id"], rephrasing_of=q["rephrasing_of"], original=orig[q["rephrasing_of"]],
                 rephrasing=q["question"], chrf=chrf(skeleton(q["question"]), orig[q["rephrasing_of"]]))
            for q in reph if q["rephrasing_of"] in orig]
    df = pd.DataFrame(rows)
    df.to_csv(D / "rephrasings.csv", index=False)
    c = df.chrf.to_numpy()
    print(f"originals {len(orig)}, rephrasings {len(reph)} (without original: {missing}), scored n = {len(df)}")
    print(f"chrF++ vs original: median {np.median(c):.4f}, 5th percentile {np.percentile(c, 5):.4f}, "
          f"mean {c.mean():.4f}, IQR [{np.percentile(c, 25):.4f}, {np.percentile(c, 75):.4f}]")
    print(f"-> {D / 'rephrasings.csv'}")


if __name__ == "__main__":
    main()
