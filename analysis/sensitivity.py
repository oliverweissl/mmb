"""Sensitivity of the stage-2 failure classes to the calibration weights (numbers in RQ2), from
runs/RQ1/analysis/sensitivity.csv (study/sensitivity/sensitivity.py). Per task and original class:
  - img<k> / txt<k>: % of failures whose image (text) part ALONE fails when scaled by k
    (k = 1.13 / 1.2: one calibration step up, w_img 3.25 / w_txt 1.5; and x1.5, x2);
  - any<k>: % where either part alone fails at that scale (a joint failure would become single-modality);
  - still_fail_w<part>-/+: % of failures that still fail with the whole corruption at one weaker / stronger
    calibration step of one weight (w_img 2.5 / 3.25, w_txt 1.0 / 1.5).
Also the reproduction rate of the stage-2 class and, per model, the share of failures with a part alone failing at x2.

  PYTHONPATH=. python analysis/sensitivity.py
"""
from __future__ import annotations

import pandas as pd

CSV = "runs/RQ1/analysis/sensitivity.csv"


def fails(s: pd.Series) -> pd.Series:
    return s < 0


def main() -> None:
    d = pd.read_csv(CSV)
    print(len(d), d.groupby(["task", "sut"]).size().to_dict(), "repro", round(d.repro.mean(), 3))
    for task, t in d.groupby("task"):
        print("==", task)
        for c, g in t.groupby("cls"):
            if c == "text" and task == "imagenet":
                continue
            row = {"n": len(g)}
            for k in ["1.13043", "1.5", "2"]:
                row[f"img{k}"] = round(fails(g[f"g_image_alone_x{k}"]).mean() * 100)
            for k in ["1.2", "1.5", "2"]:
                row[f"txt{k}"] = round(fails(g[f"g_text_alone_x{k}"]).mean() * 100)
            for ki, kt in [("1.13043", "1.2"), ("1.5", "1.5"), ("2", "2")]:
                row[f"any{kt}"] = round((fails(g[f"g_image_alone_x{ki}"]) | fails(g[f"g_text_alone_x{kt}"])).mean() * 100)
            row["still_fail_wimg-"] = round(fails(g["g_both_image_x0.869565"]).mean() * 100)
            row["still_fail_wtxt-"] = round(fails(g["g_both_text_x0.8"]).mean() * 100)
            row["still_fail_wimg+"] = round(fails(g["g_both_image_x1.13043"]).mean() * 100)
            row["still_fail_wtxt+"] = round(fails(g["g_both_text_x1.2"]).mean() * 100)
            print(c, row)
        per = t.groupby(["sut", "cls"]).apply(
            lambda g: round((fails(g["g_image_alone_x2"]) | fails(g["g_text_alone_x2"])).mean() * 100)).unstack()
        print(per)


if __name__ == "__main__":
    main()
