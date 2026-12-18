"""Interaction of the image part and the question part per confirmed stage-2 failure (reviewer M1: is a "joint"
failure a genuine interaction of the modalities, or two weak effects that simply add up in the margin?).

From the stored stage-2 margins of every RQ1 run (stage2_isolation.json: g0 = g(seed), g_img = image part alone,
g_txt = question part alone, g_both = the failing corruption; the same canonical scorer as the paper, no re-scoring):
  I = g_both - g_img - g_txt + g0                  (factorial interaction in the log-probability margin)
  g_add = g_img + g_txt - g0                       (margin predicted by additivity: both drops added to the seed)
I < 0: super-additive (together they lower the margin more than the sum of the parts), I = 0: additive, I > 0:
sub-additive. Margins are stored at bf16 resolution (multiples of 1/8 at these magnitudes), so |I| <= 0.1 means
"no measurable interaction"; a wider band (|I| <= 0.5) is reported as a robustness check.
Key question for a joint failure: does the additive prediction already cross the boundary (g_add < 0, two weak effects
adding up), or is super-additivity needed (g_add >= 0 > g_both)?
(isolation.py stores "interaction" with the opposite sign: (g0 - g_both) - (g0 - g_img) - (g0 - g_txt) = -I.)

  PYTHONPATH=. python analysis/interaction.py        # CPU; -> runs/RQ1/analysis/interaction.csv + summary
"""
from __future__ import annotations

import glob
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, "analysis")
from rq1 import OUT, ROOT, SUTS, TASKS, stage2_class, wilson  # noqa: E402

CSV = OUT / "interaction.csv"
TOL, TOL_WIDE = 0.1, 0.5


def collect() -> pd.DataFrame:
    rows = []
    for p in sorted(glob.glob(str(ROOT / "runs" / "*" / "*" / "*" / "stage2_isolation.json"))):
        run = Path(p).parent
        cls = stage2_class(str(run))
        if cls not in ("image", "text", "joint", "redundant"):
            continue
        j = json.loads(Path(p).read_text())
        s = json.loads((run / "stats.json").read_text())
        g0, gi, gt, gb = (float(j[k]) for k in ("g0", "g_img", "g_txt", "g_both"))
        rows.append(dict(run=str(run), task=s["seed_metadata"]["task"], sut=s["run_meta"]["sut"], cls=cls,
                         g0=g0, g_img=gi, g_txt=gt, g_both=gb, I=gb - gi - gt + g0, g_add=gi + gt - g0,
                         I_stored=j.get("interaction")))
    df = pd.DataFrame(rows)
    bad = df[df.I_stored.notna() & (df.I + df.I_stored).abs().gt(1e-6)]
    assert bad.empty, f"{len(bad)} runs: stored interaction is not -I"
    return df


def pct(m) -> str:
    m = np.asarray(m, bool)
    if not len(m):
        return "--"
    lo, hi = wilson(int(m.sum()), len(m))
    return f"{100 * m.mean():.0f} [{100 * max(lo, 0):.0f},{100 * min(hi, 1):.0f}]"


def summarise(g: pd.DataFrame) -> dict:
    return dict(n=len(g), I_med=round(g.I.median(), 3), I_q25=round(g.I.quantile(.25), 3),
                I_q75=round(g.I.quantile(.75), 3),
                super=pct(g.I < -TOL), additive=pct(g.I.abs() <= TOL), sub=pct(g.I > TOL),
                super_wide=pct(g.I < -TOL_WIDE), additive_wide=pct(g.I.abs() <= TOL_WIDE),
                add_crosses=pct(g.g_add < 0), needs_super=pct((g.g_add >= 0) & (g.g_both < 0)),
                needs_super_wide=pct((g.g_add >= 0) & (g.g_both < 0) & (g.I < -TOL_WIDE)),
                I_rel_med=round((g.I / (g.g0 - g.g_both)).median(), 3),
                drop_img_med=round((g.g0 - g.g_img).median(), 3), drop_txt_med=round((g.g0 - g.g_txt).median(), 3),
                drop_both_med=round((g.g0 - g.g_both).median(), 3))


def main() -> None:
    df = collect()
    df.to_csv(CSV, index=False)
    print(f"{len(df)} confirmed stage-2 failures -> {CSV}; classes: {df.cls.value_counts().to_dict()}")
    print(f"I < -{TOL}: super-additive; |I| <= {TOL}: additive; I > {TOL}: sub-additive (shares %, Wilson 95%)."
          " add_crosses: additive prediction g_add < 0; needs_super: g_add >= 0 but g_both < 0 (_wide: and I < -0.5);"
          " I_rel: I / (g0 - g_both), the interaction as a share of the total margin drop\n")
    pd.set_option("display.width", 300); pd.set_option("display.max_columns", 30)
    rows = [dict(task=t, sut=s, cls=c, **summarise(g)) for (t, s, c), g in df.groupby(["task", "sut", "cls"])]
    print(pd.DataFrame(rows).to_string(index=False))
    print("\npooled over models")
    rows = [dict(task=t, cls=c, **summarise(g)) for (t, c), g in df.groupby(["task", "cls"])]
    print(pd.DataFrame(rows).to_string(index=False))
    j = df[df.cls == "joint"]
    print("\njoint, all settings:", summarise(j))


if __name__ == "__main__":
    main()
