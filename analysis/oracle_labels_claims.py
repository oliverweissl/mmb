"""What the hand labels mean for the paper's claims that use the question oracle. POST HOC: written after the labels were
known (the measures fixed in advance are those of analysis/oracle_labels.py); description, not a new evaluation.

1 Patterns: the 48 pairs by what changed (on the normalised question): object word intact or misspelled, other words
  changed ("reworded", a/an ignored) or not, "image" misspelled; per labeller the share accepted, next to the oracle.
2 Claims: the oracle verdict of every changed question is replaced by a draw from the labels. A question on the sheet
  takes its label. Any other question is accepted with probability P(same | oracle verdict), whose uncertainty is a
  Jeffreys Beta posterior at Kish's effective sample size of the weighted labels; a question has one label wherever it
  occurs. An unchanged question is valid. Image verdicts, stability, classes and transfer stay as they are. Variants:
    common    P depends on the verdict only (24 pairs each),
    method    P depends on verdict and method (12 pairs each; drawn per method and question),
    object    P depends on the verdict and on whether the object word is intact (small cells, see the table).
  Each claim: value under the oracle, then median [2.5%, 97.5%] over DRAWS draws, for labeller 1 and labeller 2.
Assumption that 48 pairs cannot test: inside a cell, acceptance does not depend on class, stability, transfer or model.
ImageNet: no ImageNet question was labelled, so its verdicts stay as they are; the script prints how far they could move.

  PYTHONPATH=. taskset -c 0-3,8-31 python analysis/oracle_labels_claims.py
"""
from __future__ import annotations

import json
import sys

import numpy as np
import pandas as pd
from scipy.stats import binomtest

sys.path.insert(0, "analysis")
from baseline import holm  # noqa: E402
from oracle_labels import HERE, KEYDIR, read_sheet  # noqa: E402
from oracles import pope_object  # noqa: E402
from rq1 import SUTS  # noqa: E402

DRAWS = 2000
RQ1 = "runs/RQ1/analysis/"
B = lambda s: s.astype(str).str.lower() == "true"


def parts(seed: str, norm: str, obj: str) -> tuple[bool, bool, bool]:
    """(object intact, reworded, image misspelled) of a normalised question."""
    f = lambda t: ["a" if w == "an" else w for w in t.lower().replace("?", "").replace("imange", "image").split()]
    s, n, o = f(seed), [w for w in f(norm) if w != "-"], obj.lower().split()
    intact = f" {' '.join(o)} " in f" {' '.join(n)} "
    i = next(k for k in range(len(s)) if s[k:k + len(o)] == o)
    skip = set(range(i, i + len(o))) | {len(s) - 1}
    reworded = len(n) != len(s) or any(a != b for k, (a, b) in enumerate(zip(s, n)) if k not in skip)
    return intact, reworded, not any(w in ("image", "imange") for w in n)


def load() -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Failures of both searches (random_validity.py), MMBA triage rows, seed pairs."""
    v = pd.read_csv("runs/RQ1_RANDOM/analysis/validity_inputs.csv", keep_default_na=False)
    v = v[B(v.img_seed_top1)].copy()
    v["img"], v["q_ok"] = B(v.img_fail_top1), B(v.qn_fail_ok)
    t = pd.read_csv(RQ1 + "triage_more.csv")
    o = pd.read_csv(RQ1 + "oracles.csv")[["run", "q_seed", "q_fail", "qn_fail", "qn_deep", "protect", "transfers"]]
    t = t.merge(o, on="run")
    t = t[B(t.img_seed_top1)].copy()
    tr = pd.read_csv(RQ1 + "transfer.csv")
    tr = tr[tr.target != tr.source]
    t["n_other"] = t.run.map((tr.ans_fail != tr.truth).groupby(tr.run).sum())
    return v, t, pd.read_csv("runs/RQ1_RANDOM/analysis/baseline_pairs.csv")


def cells(q: pd.DataFrame, variant: str) -> pd.Series:
    c = np.where(q.ok, "valid", "invalid").astype(object)
    if variant == "method":
        c = c + "/" + q.method
    if variant == "object":
        c = c + np.where(q.intact, "/object intact", "/object changed")
    return pd.Series(c, q.index)


def main() -> None:
    key = pd.read_csv(KEYDIR / "key.csv")
    lab = [read_sheet(HERE / "sheets" / f"sheet_labeller{i}.csv", key, i).sort_values("q_fail").reset_index(drop=True)
           for i in (1, 2)]
    v, t, pairs = load()
    norm = v.drop_duplicates("q_fail").set_index("q_fail").qn_fail

    # 1 patterns
    m = lab[0][["q_seed", "q_fail", "method", "oracle", "weight"]].copy()
    m["L1"], m["L2"] = lab[0].human, lab[1].human
    m[["intact", "reworded", "img_typo"]] = [parts(a, norm[b], pope_object(a)) for a, b in zip(m.q_seed, m.q_fail)]
    m["short"] = [len(pope_object(a).split()[-1]) <= 3 and " " not in pope_object(a) for a in m.q_seed]
    m["split"] = [i and b.count(" ") > n.count(" ") for i, b, n in zip(m.intact, m.q_fail, m.q_fail.map(norm))]
    m["pattern"] = (np.where(m.intact, "object intact", np.where(m.short, "object changed (<= 3 letters)",
                    "object changed (longer)")) + np.where(m.reworded, ", reworded", ", not reworded"))
    g = m.groupby("pattern").agg(pairs=("oracle", "size"), oracle=("oracle", "sum"), L1=("L1", "sum"), L2=("L2", "sum"))
    print("accepted per pattern\n" + g.to_string())
    for name, sel in (("rejected by the oracle, accepted by", ~m.oracle), ("accepted by the oracle, rejected by", m.oracle)):
        for L in ("L1", "L2"):
            d = m[sel & (m[L] != m.oracle)]
            print(f"{name} {L}: {len(d)} pairs: " + "; ".join(f"{k} {n}" for k, n in d.pattern.value_counts().items())
                  + f"; with misspelled 'image' {d.img_typo.sum()}")
    swap = lambda o, n: any(len(a) == len(b) and a != b and sorted(a) == sorted(b) for a in o.split() for b in n.split())
    m["typo"] = np.where(m.intact, "none", np.where([swap(pope_object(a), norm[b]) for a, b in zip(m.q_seed, m.q_fail)],
                                                    "letters swapped", "letter replaced or other"))
    show = lambda by: m.groupby(by)[["oracle", "L1", "L2"]].sum().assign(pairs=m.groupby(by).size()).to_string()
    print("accepted by object typo\n" + show(["short", "typo"]))
    print("accepted, object intact, not reworded, by whether a word is split\n"
          + m[m.intact & ~m.reworded].groupby("split")[["oracle", "L1", "L2"]].agg(["sum", "size"]).to_string())
    print("statement instead of question (There is / There's):\n"
          + m[m.intact | ~m.short].assign(st=lambda d: d.q_fail.str.replace("Th ere", "There").str.startswith("There"))
          .groupby("st")[["oracle", "L1", "L2"]].agg(["sum", "size"]).to_string())

    # how many distinct questions a complete labelling would need
    c = v[v.q_fail != v.q_seed]
    for task, d in c.groupby("task"):
        print(f"distinct changed questions, both searches, {task}: {d.q_fail.nunique()} in {len(d)} failures; on the sheets "
              f"{d.q_fail[d.q_fail.isin(m.q_fail)].nunique()} covering {d.q_fail.isin(m.q_fail).sum()} failures")
    d = t[t.q_deep.notna() & (t.q_deep != t.q_seed)]
    print("distinct strengthened questions not among them:",
          {k: g.q_deep[~g.q_deep.isin(c.q_fail)].nunique() for k, g in d.groupby("task")})

    # 2 claims
    rows = pd.concat([
        v[(v.task == "pope")].assign(use="fail", method=v.arm)[["use", "method", "run", "q_seed", "q_fail", "qn_fail", "q_ok"]]
        .rename(columns=dict(q_fail="q", qn_fail="n", q_ok="ok")),
        t[(t.task == "pope") & t.q_deep.notna() & t.qn_deep.notna()]
        .assign(use="deep", method="mmba", ok=lambda d: B(d.qn_deep_ok))[["use", "method", "run", "q_seed", "q_deep", "qn_deep", "ok"]]
        .rename(columns=dict(q_deep="q", qn_deep="n"))], ignore_index=True)
    rows["changed"] = rows.q != rows.q_seed
    rows["intact"] = [parts(a, b, pope_object(a))[0] for a, b in zip(rows.q_seed, rows.n)]
    tp = t[t.task == "pope"]
    P = {a: v[(v.task == "pope") & (v.arm == a)] for a in ("mmba", "random")}
    rv = pd.read_csv("runs/RQ1_RANDOM/analysis/validity.csv").set_index(["task", "sut"])
    pp = {s: pairs[(pairs.task == "pope") & (pairs.sut == s)] for s in SUTS}
    pim = rv.loc["imagenet"].p.to_dict()

    def claims(fail: dict, deep: dict) -> dict:
        """All claim numbers from question verdicts per run."""
        r = {}
        val = {a: d.img & d.run.map(fail) for a, d in P.items()}
        for a, d in P.items():
            r[f"valid share, {a}, pooled"] = 100 * val[a].mean()
            for s in SUTS:
                r[f"valid share, {a}, {s}"] = 100 * val[a][d.sut == s].mean()
        r["valid share, mmba - random, pooled"] = r["valid share, mmba, pooled"] - r["valid share, random, pooled"]
        good = {a: set(P[a].run[val[a]]) for a in P}
        ps = []
        for s in SUTS:
            x, y = pp[s].run_mmba.isin(good["mmba"]), pp[s].run_random.isin(good["random"])
            n = rv.loc[("pope", s)].n_base
            r[f"seeds with a valid failure, {s}: mmba"], r[f"seeds with a valid failure, {s}: random"] = \
                100 * x.sum() / n, 100 * y.sum() / n
            r[f"seeds with a valid failure, {s}: ratio"] = x.sum() / y.sum()
            b, c = int((x & ~y).sum()), int((~x & y).sum())
            ps.append(float(binomtest(min(b, c), b + c, 0.5).pvalue) if b + c else 1.0)
            r[f"mmba better and Holm p < 0.05, {s}"] = (b > c)
        h = holm([pim[s] for s in SUTS] + ps)
        for j, s in enumerate(SUTS):
            r[f"mmba better and Holm p < 0.05, {s}"] = float(r[f"mmba better and Holm p < 0.05, {s}"] and h[3 + j] < 0.05)
        r["mmba better and Holm p < 0.05, at least 5 of 6 (ImageNet as is)"] = float(
            sum(r[f"mmba better and Holm p < 0.05, {s}"] for s in SUTS) >= 2)
        qok = tp.run.map(fail).astype(bool)
        vv = B(tp.img_fail_top1) & qok
        act = vv & B(tp.stable5)
        for s in SUTS:
            k = tp.sut == s
            r[f"actionable share, {s}"] = 100 * act[k].mean()
            r[f"text-driven invalid, {s}"] = 100 * (~vv[k & (tp.cls == "text")]).mean()
            r[f"text-driven actionable, {s}"] = 100 * act[k & (tp.cls == "text")].mean()
            r[f"image/joint actionable, {s}"] = 100 * act[k & (tp.cls != "text")].mean()
            e = k & (tp.cls == "text") & tp.run.isin(deep)
            r[f"strengthened text-driven invalid, {s}"] = 100 * (~(B(tp.img_deep_top1[e]) & tp.run[e].map(deep).astype(bool))).mean()
        r["actionable share, pooled"] = 100 * act.mean()
        r["text-driven invalid, pooled"] = 100 * (~vv[tp.cls == "text"]).mean()
        r["invalid share, mmba, pooled"] = 100 * (~vv).mean()
        r["of the invalid: question rejected"] = 100 * (~qok[~vv]).mean()
        sh, sp = tp.n_other == 2, tp.n_other == 0
        r["invalid, fails on all three models"], r["invalid, model-specific"] = 100 * (~vv[sh]).mean(), 100 * (~vv[sp]).mean()
        r["invalid, shared - specific"] = r["invalid, fails on all three models"] - r["invalid, model-specific"]
        r["valid, transfers to another model"], r["valid, does not transfer"] = 100 * vv[tp.n_other > 0].mean(), 100 * vv[sp].mean()
        return r

    def verdicts(ok: np.ndarray) -> dict:
        f = rows.use == "fail"
        return claims(dict(zip(rows.run[f], ok[f])), dict(zip(rows.run[~f], ok[~f])))

    ref = verdicts(rows.ok.to_numpy())
    out = pd.DataFrame({"oracle": ref})
    for variant in ("common", "method", "object"):
        rc = cells(rows, variant)
        unit = pd.factorize(rows.q + ("|" + rows.method if variant == "method" else ""))[0]
        for i, L in enumerate(("L1", "L2"), 1):
            d = m.rename(columns=dict(oracle="ok"))
            mc = cells(d, variant)
            known = rows.q.map(dict(zip(d.q_fail, d[L]))).to_numpy(object)
            rng = np.random.default_rng(0)
            ab = {}
            for c in sorted(rc.unique()):
                e = d[mc == c]
                w = e.weight.to_numpy()
                n = w.sum() ** 2 / (w ** 2).sum() if len(e) else 0.0
                p = w[e[L].to_numpy(bool)].sum() / w.sum() if len(e) else 0.5
                ab[c] = (p * n + 0.5, (1 - p) * n + 0.5)
                print(f"{variant} L{i} {c}: P(same) {100 * p:.0f}% from {len(e)} pairs (effective {n:.1f})")
            res = []
            for _ in range(DRAWS):
                p = rc.map({c: rng.beta(*x) for c, x in ab.items()}).to_numpy(float)
                ok = rng.random(unit.max() + 1)[unit] < p
                ok = np.where(pd.notna(known), known == True, ok)  # noqa: E712
                res.append(verdicts(np.where(rows.changed, ok, True).astype(bool)))
            res = pd.DataFrame(res)
            out[f"{variant} L{i}"] = [f"{res[c].mean():.2f}" if "Holm" in c else "{:.4g} [{:.4g}, {:.4g}]".format(
                *(float(f"{x:.3g}") for x in res[c].quantile([.5, .025, .975]))) for c in out.index]
    out["oracle"] = out.oracle.map(lambda x: f"{x:.3g}")
    pd.set_option("display.width", 250)
    print("\nclaims (rows 'Holm': share of draws in which it holds)\n" + out.to_string())
    out.to_csv(HERE / "claims.csv", index_label="claim")

    # ImageNet: question verdicts were not labelled
    d = t[t.task == "imagenet"]
    img, q, ch = B(d.img_fail_top1), B(d.qn_fail_ok), d.q_fail != d.q_seed
    print("\nImageNet per model: failures, valid %, question changed %, rejected by the question oracle %, valid % if every "
          "changed question were accepted / rejected")
    for s in SUTS:
        k = d.sut == s
        print(f"  {s}: {k.sum()}, {100 * (img & q)[k].mean():.0f}, {100 * ch[k].mean():.0f}, {100 * (~q[k]).mean():.1f}, "
              f"{100 * img[k].mean():.0f} / {100 * (img & ~ch)[k].mean():.0f}")


if __name__ == "__main__":
    main()
