"""Language prior: do failures move toward the answer the content-free prior favours, and does this differ by class?

The prior is the source model's answer distribution for the seed question with a uniform grey image (stats.json:
prior_logprobs, prior_g = log p(truth) - max log p(wrong)). Per confirmed failure (classes image/text/joint):
  prior_wrong = the prior's preferred wrong answer (argmax of prior_logprobs over the wrong options; POPE: the other one);
  fail answer = the source model's answer to the stage-1 failing input (transfer.csv ans_fail with target == source,
                failures.csv 'wrong', the stage-2 replay of the same input, as fallback);
  match = fail answer == prior_wrong.
On POPE every failure answers the other option, so match is trivially 100%; the informative quantity there is
prior_against = prior_g < 0 (the prior already prefers the wrong answer), compared with its rate over all seeds and the
non-failing seeds. On ImageNet match is compared with 1/15 (uniform over the wrong options), the share of the cell's most
frequent failing answer, and a permutation baseline (each failure's answer against the prior_wrong of a random other
failure of the same cell whose truth differs from the answer; 1000 shuffles).
Per model x task also: share of seeds with prior_g < 0 and the failure rate on those seeds vs the others (Fisher exact
test); POPE: share of failures flipping yes->no and no->yes per class, next to the share of seeds whose truth is yes.

Finding built into the design: the grey image makes the prior's top answer constant per model x task (every ImageNet
seed shares one question; every POPE prior says No), recorded as prior_top/prior_top_share. So on POPE prior_against
is the same as truth == Yes, and on ImageNet match = "the failing answer is that one constant class". The graded test
auc_prior is therefore computed within a truth group: P(prior_g of a failing seed < prior_g of a non-failing seed),
POPE per truth value (the question's object varies), ImageNet pooled over seeds (prior_g then varies only with the class).

  PYTHONPATH=analysis python analysis/prior.py   # -> runs/RQ1/analysis/prior.csv (+ prior_failures.csv per failure)
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import fisher_exact, mannwhitneyu

from rq1 import OUT, SUTS, TASKS

CLS = ("image", "text", "joint")


def prior_of(run: str) -> dict:
    s = json.loads((Path(run) / "stats.json").read_text())
    cats, lp, t = s["categories"], np.asarray(s["prior_logprobs"], float), s["categories"].index(s["truth"])
    wrong = np.delete(np.arange(len(cats)), t)
    return dict(prior_g=float(s["prior_g"]), prior_g_check=float(lp[t] - lp[wrong].max()),
                prior_wrong=cats[int(wrong[np.argmax(lp[wrong])])], prior_top=cats[int(np.argmax(lp))], n_cats=len(cats))


def main() -> None:
    rng = np.random.default_rng(0)
    runs = pd.read_csv(OUT / "runs.csv")
    runs["found"] = runs.found.astype(bool)
    runs = runs.join(pd.DataFrame([prior_of(r) for r in runs.run], index=runs.index))
    assert np.allclose(runs.prior_g, runs.prior_g_check, atol=1e-3), "prior_g is not log p(truth) - max log p(wrong)"
    F = pd.read_csv(OUT / "failures.csv")
    tr = pd.read_csv(OUT / "transfer.csv")
    tr = tr[tr.target == tr.source].set_index("run")
    F["ans_fail"] = F.run.map(tr.ans_fail).fillna(F.wrong)
    F["reproduced"] = F.ans_fail != F.truth
    F["agrees_stage2"] = F.ans_fail == F.wrong
    F = F.merge(runs[["run", "prior_g", "prior_wrong", "prior_top"]], on="run")
    F["fail_ans"] = F.ans_fail.where(F.reproduced, F.wrong)   # a replay that lands on the truth: use the stage-2 answer
    F["match"] = F.fail_ans == F.prior_wrong
    F["prior_against"] = F.prior_g < 0
    F.to_csv(OUT / "prior_failures.csv", index=False)

    rows = []
    for t in TASKS:
        for s in SUTS:
            g = runs[(runs.task == t) & (runs.sut == s)]
            neg = g.prior_g < 0
            tab = [[(g.found & neg).sum(), (~g.found & neg).sum()], [(g.found & ~neg).sum(), (~g.found & ~neg).sum()]]
            base = dict(task=t, sut=s, seeds_prior_against=neg.mean(),
                        fail_rate_prior_against=g.found[neg].mean() if neg.any() else np.nan,
                        fail_rate_prior_for=g.found[~neg].mean(), fisher_p=fisher_exact(tab)[1],
                        prior_against_nonfailing=neg[~g.found].mean(), seeds_truth_yes=(g.truth == "Yes").mean(),
                        prior_top=g.prior_top.value_counts().index[0], prior_top_share=g.prior_top.value_counts(normalize=True).iloc[0])
            groups = [g[g.truth == v] for v in ("Yes", "No")] if t == "pope" else [g]
            for name, h in zip(("auc_prior_yes", "auc_prior_no") if t == "pope" else ("auc_prior",), groups):
                a, b = -h.prior_g[h.found], -h.prior_g[~h.found]     # higher = prior more against the truth
                base[name] = mannwhitneyu(a, b).statistic / (len(a) * len(b)) if len(a) and len(b) else np.nan
                base[name + "_p"] = mannwhitneyu(a, b).pvalue if len(a) and len(b) else np.nan
            f_all = F[(F.task == t) & (F.sut == s)]
            for c in CLS + ("all",):
                f = f_all if c == "all" else f_all[f_all.cls == c]
                r = dict(base, cls=c, failures=len(f))
                if len(f):
                    r.update(match=f.match.mean(), prior_against=f.prior_against.mean(),
                             reproduced=f.reproduced.mean(), agrees_stage2=f.agrees_stage2.mean())
                    if t == "imagenet":
                        r["chance_uniform"] = 1 / 15
                        r["chance_top_answer"] = f.fail_ans.value_counts(normalize=True).iloc[0]
                        r["top_answer"] = f.fail_ans.value_counts().index[0]
                        r["match_prior_top"] = (f.fail_ans == f.prior_top).mean()
                        ans, pw, tru = f.fail_ans.to_numpy(), f.prior_wrong.to_numpy(), f.truth.to_numpy()
                        sims = []
                        for _ in range(1000):
                            perm = rng.permutation(len(f))
                            ok = tru[perm] != ans          # the shuffled prior_wrong must be a wrong option here
                            sims.append((pw[perm][ok] == ans[ok]).mean() if ok.any() else np.nan)
                        r["chance_permutation"] = np.nanmean(sims)
                    else:
                        r["yes_to_no"] = (f.truth == "Yes").mean()
                        r["no_to_yes"] = (f.truth == "No").mean()
                rows.append(r)
    P = pd.DataFrame(rows)
    P.to_csv(OUT / "prior.csv", index=False)
    pd.set_option("display.width", 250); pd.set_option("display.max_columns", 40)
    print(P.round(3).to_string(index=False))


if __name__ == "__main__":
    main()
