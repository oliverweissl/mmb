"""Every number of the paper's Example Results subsection (four worked failures), from the RQ1 analysis CSVs and run folders.

Examples (task, model, seed index), as in the paper:
  E1 POPE, Ministral-3-3B, seed 172 (item pope_431): text-driven, valid and stable ("ten nis racket")
  E1b POPE, Ministral-3-3B, seed 126: the identical failing question on another image (one regression test, two images)
  E2 POPE, InternVL3.5-4B, seed 172 (same item): joint, valid but flaky (same question edit)
  E3 ImageNet, Ministral-3-3B, seed 112: image-driven clock -> airplane, valid but flaky
  E4 POPE, Qwen3.5-4B, seed 153 (item pope_2687): text-driven "Is there a act in the picture on the image?", stable but
     invalid (the edits no longer ask the seed question, NLI entailment 0.00), fails on both other models. Replaces the
     earlier Ministral seed 184 ("beq"), which the oracle rejected only for rewording (see --e4)

Per example: seed, questions and answers; part-alone confidence in the wrong answer, sigma(-g0 (1 - rm)), and margin
removal rm (stage 2, failures.csv); validity (image oracle on the failing image; question oracle strict / default / lenient
and the one-typo rule of actionable.csv); repairs by the five controls (remedy.csv + triage_more.csv, via review3.table)
and by the two remedies (spelling corrector = text, median filter = image); transfer (transfer.csv, g_fail < 0 on the
other model); strengthening margins g at 1x..2x of the failing input (deep.csv; g > 0 = the true answer is back).

Typicality (--typicality, or printed after the examples): how common each example's pattern is per model and pooled,
in % with Wilson 95% CIs, over the RQ3 base (failures whose seed the image oracle judges correct, review3.table().base):
  E1 pattern: POPE text-driven failures that are valid, stable (0/5 controls) and repaired by the spelling corrector;
  E2 pattern: POPE text-driven failures that transfer to another model, where that model's own failure on the same seed
     is joint (class on the other model = its own stage-2 class; stage 2 was not re-run on transferred inputs), and the
     stricter variant where both failures also share the identical failing question;
  E3 pattern: ImageNet image-driven failures that are valid, repaired by the one-pixel shift, and not deepened (strengthening
     never reaches g <= -1);
  E4 pattern: POPE text-driven failures that are invalid, stable (0/5 controls) and fail on both other models.

E4 replacement candidates (--e4): POPE text-driven failures that are stable (0/5 controls), fail on both other models,
are invalid under the strict, default/lenient and one-typo question rules, whose normalized question is word-aligned with
the seed and keeps every non-object word (within the one-typo tolerance) while the queried object word is broken beyond it
(osa > 1 for words of up to 3 letters, > 2 otherwise), and whose NLI entailment with the seed is < 0.5. Sorted by length
and edit distance; also the pooled share of this stricter E4 pattern among text-driven POPE failures (RQ3 base).

Shared questions (--shared, also printed by default): actionable POPE text-driven failures (RQ3 base, act5) whose exact
failing question is also the failing question of another actionable failure on a different image (seed item), pooled
over models, with the groups.

Generalisation (--general, also printed by default): one fact per example beyond the anecdote, RQ3 base, Wilson 95% CIs:
  E2  POPE text-driven failures whose seed also fails on another model: that model's failure is joint / image-driven;
      joint failures repaired by a one-modality remedy (spelling corrector or median filter) vs the mean control;
  E3  non-deepened ImageNet image-driven failures whose margin changes sign at least twice over 1x..2x; shift-repaired
      ImageNet image-driven failures also repaired by at least one other control;
  E4  POPE failures that fail on both other models vs on neither: share invalid (default question rule & image oracle).

  PYTHONPATH=. python analysis/examples.py [--typicality | --e4 | --shared | --general]
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, "analysis")
import review3  # noqa: E402
from rq1 import OUT, wilson  # noqa: E402

EXAMPLES = [("E1", "pope", "ministral", 172), ("E1b", "pope", "ministral", 126), ("E2", "pope", "internvl", 172),
            ("E3", "imagenet", "ministral", 112), ("E4", "pope", "qwen", 153)]
CONTROLS = {"ok_fail_image_noise": "image noise", "ok_fail_image_shift": "one-pixel shift",
            "ok_fail_text_ctrl": "space before ?", "ok_fail_lower_first": "lowercase first letter",
            "ok_fail_double_space": "double space"}
REMEDIES = {"ok_fail_text": "spelling corrector", "ok_fail_image": "median filter", "ok_fail_both": "both remedies"}
SCALES = ["g_x1", "g_x1.1", "g_x1.25", "g_x1.5", "g_x2"]


def conf(g):
    """Confidence in the wrong answer, sigma(-g) (as rq2.confidence)."""
    return 1 / (1 + np.exp(np.asarray(g, float)))


def b(x) -> bool | None:
    return None if pd.isna(x) else str(x).lower() == "true"


def main() -> None:
    f = pd.read_csv(OUT / "failures.csv")
    o = pd.read_csv(OUT / "oracles.csv")
    a = pd.read_csv(OUT / "actionable.csv")
    rem = pd.read_csv(OUT / "remedy.csv")
    deep = pd.read_csv(OUT / "deep.csv")
    tr = pd.read_csv(OUT / "transfer.csv")
    tri = review3.table()
    for name, task, sut, seed in EXAMPLES:
        sel = f[(f.task == task) & (f.sut == sut) & f.run.str.contains(f"_seed_{seed}_")]
        if len(sel) != 1:
            print(f"{name}: {len(sel)} matching failures, expected 1"); continue
        r = sel.iloc[0]; run = r.run
        oo, aa, dd = o[o.run == run].iloc[0], a[a.run == run].iloc[0], deep[deep.run == run].iloc[0]
        rr, tt = rem[rem.run == run].iloc[0], tri[tri.run == run].iloc[0]
        print(f"=== {name}  {task} {sut} seed {seed}  item {r['item']}  class {r.cls}\n    run {run}")
        print(f"  truth {r.truth!r} -> wrong answer {r.wrong!r}; generated answer agrees with scored: {b(tt.agree_fail)}")
        print(f"  seed question:    {oo.q_seed!r}\n  failing question: {oo.q_fail!r}\n  normalized:       {oo.qn_fail!r}"
              f"\n  question witness: {oo.q_wit!r}")
        print(f"  seed confidence in wrong answer {conf(r.g0):.4f} (g0 {r.g0:.3f})")
        print(f"  image part alone: confidence {conf(r.g0 * (1 - r.rm_img)):.4f}, margin removed {r.rm_img:.3f}")
        print(f"  question part alone: confidence {conf(r.g0 * (1 - r.rm_txt)):.4f}, margin removed {r.rm_txt:.3f}")
        print(f"  validity: image oracle keeps truth (fail) {b(oo.img_fail_top1)}; question oracle strict "
              f"{b(oo.qn_fail_ok_strict)}, default {b(oo.qn_fail_ok)}, lenient {b(oo.qn_fail_ok_lenient)}, one-typo rule "
              f"{b(aa.qn_fail_ok3)}; valid {b(aa.valid)}, valid (one-typo) {b(aa.valid3)}")
        reps = {v: b(tt[k]) for k, v in CONTROLS.items()}
        print(f"  controls repair: {reps} -> {sum(bool(x) for x in reps.values())} of 5; stable {b(tt.stable5)}")
        print(f"  remedies repair: {({v: b(rr[k]) for k, v in REMEDIES.items()})}")
        t = tr[(tr.run == run) & (tr.target != tr.source)]
        print(f"  transfer: {({x.target: f'g {x.g_fail:.3f} ans {x.ans_fail}' for x in t.itertuples()})} -> "
              f"fails on {int((t.g_fail < 0).sum())} of 2 other models")
        print(f"  strengthening g (g > 0: true answer back): " + ", ".join(f"{c[3:]}x {dd[c]:.3f}" for c in SCALES)
              + f"; reaches g <= -1: {b(dd.reached)}" + ("" if pd.isna(dd.g_deep) else f" (g {dd.g_deep:.3f})"))
        print(f"  actionable {b(aa.actionable)}")


def _share(m: pd.Series) -> str:
    m = m.astype(bool)
    if not len(m):
        return "--"
    lo, hi = wilson(int(m.sum()), len(m))
    return f"{100 * m.mean():.0f}% [{100 * lo:.0f}, {100 * hi:.0f}] ({int(m.sum())}/{len(m)})"


def _report(title: str, d: pd.DataFrame, hit: pd.Series) -> None:
    print(f"  {title}")
    for s in ("qwen", "internvl", "ministral"):
        print(f"    {s:9s} {_share(hit[d.sut == s])}")
    print(f"    {'pooled':9s} {_share(hit)}")


def typicality() -> None:
    B = lambda s: s.astype(str).str.lower().eq("true")
    t = review3.table()
    t = t[B(t.base)].copy()
    a = pd.read_csv(OUT / "actionable.csv")[["run", "valid"]].rename(columns={"valid": "valid_a"})
    rem = pd.read_csv(OUT / "remedy.csv")[["run", "ok_fail_text"]]
    deep = pd.read_csv(OUT / "deep.csv")[["run", "reached"]].rename(columns={"reached": "reached_d"})
    tr = pd.read_csv(OUT / "transfer.csv")
    tr = tr[tr.target != tr.source].assign(flip=lambda d: d.g_fail < 0)
    k = tr.groupby("run").flip.sum().rename("k").reset_index()
    t = t.merge(a, on="run").merge(rem, on="run", how="left").merge(deep, on="run", how="left").merge(k, on="run", how="left")
    t["seed_idx"] = t.run.str.extract(r"_seed_(\d+)_")[0].astype(int)
    print("\n=== Typicality (RQ3 base; share [Wilson 95%] (k/n))")
    p = t[(t.task == "pope") & (t.cls == "text")]
    _report("E1 pattern: POPE text-driven, valid & stable (0/5) & repaired by the spelling corrector", p,
            B(p.valid_a) & B(p.stable5) & B(p.ok_fail_text))
    # E2: transferred text-driven failures; class of the target model's own failure on the same seed
    allf = pd.read_csv(OUT / "failures.csv")
    allf["seed_idx"] = allf.run.str.extract(r"_seed_(\d+)_")[0].astype(int)
    q = pd.read_csv(OUT / "oracles.csv")[["run", "q_fail"]]
    allf = allf.merge(q, on="run")
    own = allf.set_index(["task", "sut", "seed_idx"])
    rows = []
    for x in tr[tr.flip & tr.run.isin(p.run)].itertuples():
        src = allf[allf.run == x.run].iloc[0]
        key = (x.task, x.target, int(src.seed_idx))
        o = own.loc[key] if key in own.index else None
        rows.append(dict(run=x.run, sut=x.source, target=x.target, has_own=o is not None,
                         joint=o is not None and o.cls == "joint",
                         joint_same_q=o is not None and o.cls == "joint" and o.q_fail == src.q_fail))
    e2 = pd.DataFrame(rows)
    _report("E2 pattern: POPE text-driven failure transfers (pairs source->target); target's own failure on the seed is joint",
            e2, e2.joint)
    _report("E2 pattern, strict: ... and both failures have the identical failing question", e2, e2.joint_same_q)
    print(f"    (target has its own failure on that seed: {_share(e2.has_own)})")
    i = t[(t.task == "imagenet") & (t.cls == "image")]
    _report("E3 pattern: ImageNet image-driven, valid & repaired by the one-pixel shift & not deepened", i,
            B(i.valid_a) & B(i.ok_fail_image_shift) & ~B(i.reached_d))
    _report("E4 pattern: POPE text-driven, invalid & stable (0/5) & fails on both other models", p,
            ~B(p.valid_a) & B(p.stable5) & (p.k == 2))


def _object_check(q0: str, qn: str, protect: str) -> tuple[bool, bool, str]:
    """(object word broken, other words changed, reason). Object broken: no word of the normalized question within the
    one-typo tolerance of the seed's object word (osa <= 1 for 3-letter words, <= 2 for longer, exact for shorter).
    Other words changed: the question is not word-aligned with the seed, or a non-object word is beyond the tolerance."""
    import json
    from rq2 import osa
    from oracles import words_of
    sw = [w.lower() for w in words_of(q0)]
    nw = qn.split()
    obj = json.loads(protect)[0].lower().split()
    tol = lambda a, b: a == b or (len(a) >= 4 and osa(a, b) <= 2) or (len(a) == 3 and len(b) == 3 and osa(a, b) <= 1)
    i0 = next((i for i in range(len(sw) - len(obj) + 1) if sw[i:i + len(obj)] == obj), None)
    pos = set(range(i0, i0 + len(obj))) if i0 is not None else set()
    broken = [w for w in obj if not any(tol(w, x) for x in nw)]
    if len(sw) != len(nw):
        other, why_o = True, f"not word-aligned ({len(sw)} vs {len(nw)} words)"
    else:
        ch = [(a, b) for i, (a, b) in enumerate(zip(sw, nw)) if i not in pos and not tol(a, b)]
        other, why_o = bool(ch), ("other words changed: " + ", ".join(f"{a}->{b}" for a, b in ch)) if ch else "rest intact"
    near = {w: min(nw, key=lambda x: osa(w, x)) for w in obj}
    why_b = ", ".join(f"object {w}->{near[w]} (osa {osa(w, near[w])}, {'broken' if w in broken else 'within one-typo tolerance'})" for w in obj)
    return bool(broken), other, f"{why_b}; {why_o}"


def e4_candidates() -> None:
    B = lambda s: s.astype(str).str.lower().eq("true")
    from rq2 import osa
    t = review3.table()
    t = t[B(t.base) & (t.task == "pope") & (t.cls == "text")]
    o = pd.read_csv(OUT / "oracles.csv")
    a = pd.read_csv(OUT / "actionable.csv")[["run", "valid"]].rename(columns={"valid": "valid_a"})
    f = pd.read_csv(OUT / "failures.csv")[["run", "g0", "rm_img", "rm_txt", "truth", "wrong"]]
    tr = pd.read_csv(OUT / "transfer.csv")
    tr = tr[tr.target != tr.source]
    k = tr.assign(flip=tr.g_fail < 0).groupby("run").flip.sum().rename("k").reset_index()
    cols = ["run", "q_seed", "q_fail", "qn_fail", "protect", "img_fail_top1", "qn_fail_ok_strict", "qn_fail_ok",
            "qn_fail_ok_lenient", "qn_fail_ok3", "qn_fail_ortho", "qn_fail_ortho3", "qn_fail_key", "qn_fail_ent"]
    d = t[["run", "sut", "stable5"]].merge(o[cols], on="run").merge(a, on="run").merge(f, on="run").merge(k, on="run", how="left")
    inval = ~B(d.qn_fail_ok_strict) & ~B(d.qn_fail_ok) & ~B(d.qn_fail_ok_lenient) & ~B(d.qn_fail_ok3)
    base_pat = ~B(d.valid_a) & B(d.stable5) & (d.k == 2)
    oc = [_object_check(q0, qn, p) for q0, qn, p in zip(d.q_seed, d.qn_fail, d.protect)]
    d["obj_broken"], d["other"], d["why"] = [x[0] for x in oc], [x[1] for x in oc], [x[2] for x in oc]
    low = d.qn_fail_ent < 0.5
    tiers = [("original (invalid & stable & fails on both others)", base_pat),
             ("+ invalid under strict, default, lenient and one-typo rules", base_pat & inval),
             ("+ object word broken (beyond one-typo tolerance)", base_pat & inval & d.obj_broken),
             ("+ NLI entailment < 0.5 (relaxed stricter E4)", base_pat & inval & d.obj_broken & low),
             ("+ nothing but the object changed (strict stricter E4)", base_pat & inval & d.obj_broken & low & ~d.other)]
    print("\n=== E4 pattern, pooled over models, share of text-driven POPE failures (RQ3 base) [Wilson 95%]")
    for name, m in tiers:
        print(f"  {name}: {_share(m)}")
    c = d[base_pat & inval].copy()
    c["len"] = c.q_fail.str.len()
    c["edits"] = [osa(x.lower(), y.lower()) for x, y in zip(c.q_fail, c.q_seed)]
    c["rank"] = (~(c.obj_broken & (c.qn_fail_ent < 0.5))).astype(int) * 2 + (~c.obj_broken).astype(int)
    c = c.sort_values(["rank", "edits", "len"])
    print(f"\n=== E4 candidates: all {len(c)} invalid-under-all-rules failures of the pattern; object broken & NLI < 0.5 first")
    for x in c.itertuples():
        m = tr[tr.run == x.run]
        print(f"- {x.sut} seed {x.run.split('_seed_')[1].split('_')[0]}: {x.q_seed!r} -> {x.q_fail!r} (normalized {x.qn_fail!r}); "
              f"truth {x.truth} -> {x.wrong}; edit distance {x.edits}")
        print(f"    question part alone conf {conf(x.g0 * (1 - x.rm_txt)):.3f}, image part alone {conf(x.g0 * (1 - x.rm_img)):.3f}; "
              f"image oracle {x.img_fail_top1}; key {x.qn_fail_key}, ortho {x.qn_fail_ortho}, ortho3 {x.qn_fail_ortho3}; "
              f"strict/default/lenient/one-typo {x.qn_fail_ok_strict}/{x.qn_fail_ok}/{x.qn_fail_ok_lenient}/{x.qn_fail_ok3}; "
              f"NLI entailment {x.qn_fail_ent:.3f}")
        print(f"    transfer g: " + ", ".join(f"{y.target} {y.g_fail:.3f} ({y.ans_fail})" for y in m.itertuples()) + f"; {x.why}")


def json_protect(w: str) -> str:
    import json
    return json.dumps([w, "image"])


def shared_questions() -> None:
    B = lambda s: s.astype(str).str.lower().eq("true")
    t = review3.table()
    t = t[B(t.base) & (t.task == "pope") & (t.cls == "text")]
    o = pd.read_csv(OUT / "oracles.csv")[["run", "item", "q_fail"]]
    d = t[["run", "sut", "act5"]].merge(o, on="run")
    a = d[B(d.act5)]
    items = a.groupby("q_fail").item.nunique()
    shared = a.q_fail.map(items) >= 2
    print(f"\n=== Shared failing questions: actionable text-driven POPE failures (RQ3 base): {len(a)}")
    print(f"  sharing their exact failing question with another actionable failure on a different image: {_share(shared)}")
    print(f"  distinct failing questions among the actionable: {a.q_fail.nunique()}; shared by >= 2 images: {int((items >= 2).sum())}")
    print("  per model: " + ", ".join(f"{s} {_share(shared[a.sut == s])}" for s in ("qwen", "internvl", "ministral")))
    for q, g in a[shared].groupby("q_fail"):
        print(f"  {q!r}: {g.item.nunique()} images, {len(g)} failures: " + ", ".join(f"{x.sut} {x.item}" for x in g.itertuples()))
    allq = d.groupby("q_fail").item.nunique()
    print(f"  (all text-driven POPE failures in the base sharing their failing question across images: "
          f"{_share(d.q_fail.map(allq) >= 2)})")


def generalise() -> None:
    B = lambda s: s.astype(str).str.lower().eq("true")
    t = review3.table()
    t = t[B(t.base)].copy()
    t["seed_idx"] = t.run.str.extract(r"_seed_(\d+)_")[0].astype(int)
    rem = pd.read_csv(OUT / "remedy.csv")[["run", "ok_fail_text", "ok_fail_image"]]
    deep = pd.read_csv(OUT / "deep.csv")[["run"] + SCALES + ["reached"]].rename(columns={"reached": "reached_d"})
    a = pd.read_csv(OUT / "actionable.csv")[["run", "valid"]].rename(columns={"valid": "valid_a"})
    tr = pd.read_csv(OUT / "transfer.csv")
    tr = tr[tr.target != tr.source]
    k = tr.assign(flip=tr.g_fail < 0).groupby("run").flip.sum().rename("k").reset_index()
    t = t.merge(rem, on="run", how="left").merge(deep, on="run", how="left").merge(a, on="run").merge(k, on="run", how="left")
    print("\n=== Generalisation (RQ3 base)")
    # E2: class of the other models' failures on the same seed
    p = t[t.task == "pope"]
    cls = p.set_index(["sut", "seed_idx"]).cls
    rows = []
    for x in p[p.cls == "text"].itertuples():
        for s in ("qwen", "internvl", "ministral"):
            if s != x.sut and (s, x.seed_idx) in cls.index:
                rows.append(dict(sut=x.sut, other=cls.loc[(s, x.seed_idx)]))
    e2 = pd.DataFrame(rows)
    print(f"  E2  POPE text-driven failure, same seed fails on another model (pairs, n = {len(e2)}): other model's failure "
          f"joint {_share(e2.other == 'joint')}, image-driven {_share(e2.other == 'image')}, text-driven {_share(e2.other == 'text')}")
    ctr = list(CONTROLS)
    for task in ("imagenet", "pope"):
        j = t[(t.task == task) & (t.cls == "joint")]
        anyr = B(j.ok_fail_text) | B(j.ok_fail_image)
        mean_ctrl = j[ctr].apply(lambda c: B(c)).mean(axis=1).mean()
        print(f"  E2  {task} joint failures (n = {len(j)}): spelling corrector repairs {_share(B(j.ok_fail_text))}, median filter "
              f"{_share(B(j.ok_fail_image))}, either {_share(anyr)}; mean control {100 * mean_ctrl:.0f}%")
    # E3
    i = t[(t.task == "imagenet") & (t.cls == "image")]
    nd = i[~B(i.reached_d)]
    s = np.sign(nd[SCALES].to_numpy(float))
    osc = (np.diff(s, axis=1) != 0).sum(axis=1) >= 2
    print(f"  E3  ImageNet image-driven, not deepened (n = {len(nd)}): margin changes sign >= 2 times over 1x..2x {_share(pd.Series(osc))}")
    allnd = t[~B(t.reached_d) & t[SCALES].notna().all(axis=1)]
    s2 = np.sign(allnd[SCALES].to_numpy(float))
    print(f"      all non-deepened failures: {_share(pd.Series((np.diff(s2, axis=1) != 0).sum(axis=1) >= 2))}")
    sh = i[B(i.ok_fail_image_shift)]
    other = sh[[c for c in ctr if c != "ok_fail_image_shift"]].apply(lambda c: B(c)).any(axis=1)
    print(f"  E3  ImageNet image-driven repaired by the shift (n = {len(sh)}): also repaired by another control {_share(other)}")
    # E4
    for task in ("pope", "imagenet"):
        g = t[t.task == task]
        print(f"  E4  {task}: invalid among failures failing on both other models {_share(~B(g.valid_a[g.k == 2]))} vs on "
              f"neither {_share(~B(g.valid_a[g.k == 0]))} (one other: {_share(~B(g.valid_a[g.k == 1]))})")


if __name__ == "__main__":
    if "--general" in sys.argv:
        generalise()
    elif "--shared" in sys.argv:
        shared_questions()
    elif "--e4" in sys.argv:
        e4_candidates()
    else:
        if "--typicality" not in sys.argv:
            main()
        typicality()
        e4_candidates()
        shared_questions()
        generalise()
