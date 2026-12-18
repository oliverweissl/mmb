"""Random-search baseline configs: copies runs/RQ1/configs (same seeds, budget, sampler, manipulator and weights as
MMBA) to runs/RQ1_RANDOM/configs with optimizer.algorithm = random. The stage-1 boundary pair then comes from the
tester's post-hoc common-scale bisection (optimizer.mmba eps/tau), followed by stage 2 as in MMBA.

  PYTHONPATH=. python study/rq1/random_configs.py
  then, per config: python run.py runs/RQ1_RANDOM/configs/<sut>__<task>.yaml --resume
  analysis: PYTHONPATH=. python analysis/baseline.py
"""
from __future__ import annotations

from pathlib import Path

import yaml

SRC = Path("runs/RQ1/configs")
DST = Path("runs/RQ1_RANDOM/configs")


def main() -> None:
    DST.mkdir(parents=True, exist_ok=True)
    for p in sorted(SRC.glob("*.yaml")):
        c = yaml.safe_load(p.read_text())
        sut, task = p.stem.split("__")
        c["optimizer"]["algorithm"] = "random"
        c["optimizer"].pop("mmba", None)
        c["optimizer"]["mmba"] = {"eps": 0.001, "tau": 0.0}   # stage-1 post-hoc bisection and stage 2 use eps / tau
        c["name"] = f"RQ1R_{task}_{sut}"
        c["save_dir"] = f"runs/RQ1_RANDOM/runs/{task}/{sut}"
        (DST / p.name).write_text(yaml.safe_dump(c, sort_keys=False))
        print(p.name, c["optimizer"])


if __name__ == "__main__":
    main()
