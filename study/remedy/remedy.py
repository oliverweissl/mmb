"""Remedy analysis: does the failure class (image / text / joint) predict which cheap inference-time fix repairs a
failure? Every confirmed RQ1 failure is re-scored on its SOURCE model only, with
  - text fix: a dictionary spelling corrector (below), applied to the question;
  - image fix: 3x3 median filter (feature squeezing, Xu et al., NDSS 2018), PIL ImageFilter.MedianFilter(3);
  - both fixes together; and no fix (reproduction of the failure / seed);
each on the failing input (stage1_on.png + failing question) and on the seed (anchor_recon.png + seed question: does
the fix keep clean inputs correct?). ok_fail_* = repaired (answer equals the truth again), ok_seed_* = retained.

Text corrector (pure Python, never looks at the seed question: a remedy, not an oracle), per question:
  1. remove format characters (Unicode category Cf: zero-width space/joiners, ...);
  2. map confusable letters to Latin (a subset of the Unicode TR39 confusables table for Cyrillic and Greek);
  3. remove remaining junk characters (non-ASCII symbols and marks; non-letters glued inside a word when the
     letters alone form a dictionary word);
  4. re-join split words: adjacent tokens a b become ab when ab is a dictionary word and not both parts are words
     (single letters other than a/I do not count as words), or when ab is more frequent than the rarer part;
  5. Norvig-style correction of every word not in the dictionary: candidates at edit distance 1 (delete, transpose,
     replace, insert), else 2, from /usr/share/dict/american-english (lowercase match); a rare entry that the dictionary
     lists only capitalised and that has no whole-word GPT-2 token ('Mani') is corrected when a common lowercase word is
     one edit away; transpositions are preferred, then candidates keeping the first letter, then same-length ones (transposition/replacement), then
     lowercase entries, then the most frequent one
     (frequency proxy: the BPE rank of the word in the GPT-2 vocabulary from the local HF cache, since Norvig's corpus
     counts are not available offline), ties alphabetically. Case and surrounding punctuation are kept.

  PYTHONPATH=. python study/remedy/remedy.py --check   # CPU: corrector diagnostics on all failing questions
  PYTHONPATH=. python study/remedy/remedy.py           # GPU: runs/RQ1/analysis/remedy.csv (resumable per source)
"""
from __future__ import annotations

import gc
import glob
import json
import re
import string
import sys
import unicodedata
from functools import lru_cache
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image, ImageFilter

sys.path.insert(0, "analysis")
sys.path.insert(0, "study/transfer")
from rq1 import OUT, SUTS  # noqa: E402
from transfer import failures, margin, ministral_dates, model_id  # noqa: E402

CSV = OUT / "remedy.csv"
DICT = Path("/usr/share/dict/american-english")
GPT2_VOCAB = "~/.cache/huggingface/hub/models--gpt2-large/snapshots/*/vocab.json"
BPE_SPACE = chr(0x120)   # GPT-2's marker of a leading space
# Unicode TR39 confusables (subset): Cyrillic and Greek letters that render like Latin ones
CONFUSABLES = {chr(c): l for c, l in (
    (0x430, "a"), (0x441, "c"), (0x435, "e"), (0x456, "i"), (0x458, "j"), (0x43e, "o"), (0x440, "p"), (0x455, "s"),
    (0x445, "x"), (0x443, "y"), (0x4bb, "h"), (0x501, "d"), (0x51b, "q"), (0x51d, "w"), (0x261, "g"),
    (0x410, "A"), (0x412, "B"), (0x421, "C"), (0x415, "E"), (0x41d, "H"), (0x406, "I"), (0x408, "J"), (0x41a, "K"),
    (0x41c, "M"), (0x41e, "O"), (0x420, "P"), (0x405, "S"), (0x422, "T"), (0x425, "X"), (0x4ae, "Y"), (0x3a5, "Y"),
    (0x3b1, "a"), (0x3bf, "o"), (0x3c1, "p"), (0x3b9, "i"), (0x3ba, "k"), (0x3bd, "v"), (0x3c5, "u"), (0x391, "A"),
    (0x392, "B"), (0x395, "E"), (0x396, "Z"), (0x397, "H"), (0x399, "I"), (0x39a, "K"), (0x39c, "M"), (0x39d, "N"),
    (0x39f, "O"), (0x3a1, "P"), (0x3a4, "T"), (0x3a7, "X"))}


@lru_cache(maxsize=1)
def words() -> frozenset[str]:
    return frozenset(w.lower() for w in DICT.read_text().split() if w.isalpha() and w.isascii())


@lru_cache(maxsize=1)
def lower_entries() -> frozenset[str]:
    """Entries the dictionary lists in lowercase (common words, not proper nouns or abbreviations like 'Mani', 'Ge')."""
    return frozenset(w for w in DICT.read_text().split() if w.isalpha() and w.isascii() and w.islower())


@lru_cache(maxsize=1)
def freq_rank() -> dict[str, int]:
    """Lower = more frequent: BPE id of the space-prefixed word in GPT-2 (merges are learnt in frequency order)."""
    p = next(iter(glob.glob(str(Path(GPT2_VOCAB).expanduser()))), None)
    if p is None:
        return {}
    out = {}
    for tok, i in json.loads(Path(p).read_text()).items():
        if tok.startswith(BPE_SPACE) and tok[1:].isalpha():
            w = tok[1:].lower()
            out[w] = min(out.get(w, i), i)
    return out


def rank(w: str) -> int:
    return freq_rank().get(w.lower(), 10 ** 6)


def is_word(w: str) -> bool:
    """A dictionary word; of the single letters only 'a'/'A' and the pronoun 'I' (a lowercase 'i' is a fragment)."""
    if len(w) == 1:
        return w in ("a", "A", "I")
    return w.lower() in words()


def fragment(w: str) -> bool:
    """Not a word, or a short dictionary entry that is not a common word (no whole-word GPT-2 token, e.g. 'ani', 'ge'):
    the pieces a split leaves behind."""
    return not is_word(w) or (len(w) <= 3 and (rank(w) >= 10 ** 6 or w.lower() not in lower_entries()))


def near_word(w: str) -> bool:
    """w is a dictionary word or one edit away from one."""
    w = w.lower()
    return w in words() or bool(edits1(w) & words())


def edits1(w: str) -> set[str]:
    s = [(w[:i], w[i:]) for i in range(len(w) + 1)]
    L = string.ascii_lowercase
    return ({a + b[1:] for a, b in s if b} | {a + b[1] + b[0] + b[2:] for a, b in s if len(b) > 1}
            | {a + c + b[1:] for a, b in s if b for c in L} | {a + c + b for a, b in s for c in L})


def correct_word(core: str) -> str:
    w = core.lower()
    if len(w) < 2 or not w.isalpha() or not w.isascii():
        return core
    e1 = edits1(w)
    if w in words():
        # a rare proper noun / abbreviation entry (no lowercase entry, no whole-word GPT-2 token) one edit from a
        # common lowercase word is taken as a typo ('mani' -> 'main'); every other dictionary word is kept
        if w in lower_entries() or rank(w) < 10 ** 6:
            return core
        cand = {c for c in e1 & lower_entries() if rank(c) < 10 ** 6}
    else:
        cand = e1 & words() or {e2 for e in e1 for e2 in edits1(e) if e2 in words()}
    if not cand:
        return core
    # keep the first letter if possible, prefer common lowercase entries over proper nouns/abbreviations ('Cr')
    # and same-length edits (transposition, replacement: the commonest typos in noisy-channel spelling correction,
    # Kernighan et al. 1990) over insertions/deletions ('mani' -> 'main', not 'man')
    # transpositions first (the commonest single typo: 'mani' -> 'main', 'avse' -> 'vase')
    best = min(cand, key=lambda c: (sorted(c) != sorted(w), c[0] != w[0], len(c) != len(w), c not in lower_entries(),
                                    rank(c), c))
    return best.upper() if core.isupper() and len(core) > 1 else best.capitalize() if core[0].isupper() else best


def _split(tok: str) -> tuple[str, str, str]:
    return re.match(r"^(\W*)(.*?)(\W*)$", tok).groups()


def normalize(q: str) -> str:
    q = "".join(c for c in unicodedata.normalize("NFC", q) if unicodedata.category(c) != "Cf")
    q = "".join(CONFUSABLES.get(c, c) for c in q)
    return "".join(c for c in q if c.isascii() or not unicodedata.category(c).startswith(("S", "M")))


def _joinable(x: str, y: str) -> str | None:
    """Letters of x y as one token if the two may be glued (no punctuation between them, at least 4 letters, so that
    'a tv' does not become 'at'), else None."""
    p0, a, p1 = _split(x)
    q0, b, q1 = _split(y)
    return p0 + a + b + q1 if a and b and not p1 and not q0 and (a + b).isalpha() and len(a + b) >= 4 else None


def _join_pass(toks: list[str], ok) -> list[str]:
    out = []
    for tok in toks:
        if out and (j := _joinable(out[-1], tok)) is not None and ok(_split(out[-1])[1], _split(tok)[1]):
            out[-1] = j
        else:
            out.append(tok)
    return out


def rejoin(toks: list[str]) -> list[str]:
    """Pass 1: two fragments (see fragment()) whose join is a word or one edit from one ('m ain', 'ch cir').
    Pass 2: a fragment and a word whose join is a word ('th ere'), a single-letter fragment and a word whose join is one
    edit from a word ('i mgae'), or two words whose join is more frequent than the rarer part ('per son')."""
    toks = _join_pass(toks, lambda a, b: fragment(a) and fragment(b) and near_word(a + b))
    return _join_pass(toks, lambda a, b: is_word(a + b) and (fragment(a) or fragment(b)
                                                            or rank(a + b) < max(rank(a), rank(b)))
                      or (min(len(a), len(b)) == 1 and not is_word(a if len(a) == 1 else b) and near_word(a + b)))


def correct(q: str) -> str:
    out = []
    for tok in rejoin(normalize(q).split()):
        pre, core, post = _split(tok)
        if core and not core.isalpha():   # junk non-letters glued inside a word: drop them if the rest is a word
            letters = "".join(c for c in core if c.isalpha())
            core = letters if is_word(letters) else core
        out.append(pre + correct_word(core) + post)
    return " ".join(out)


def median(img: Image.Image) -> Image.Image:
    return img.filter(ImageFilter.MedianFilter(3))


# ---------------------------------------------------------------- CPU diagnostics

def check() -> None:
    F = pd.DataFrame(failures())
    F["fixed"] = F.q.map(correct)
    F["seed_fixed"] = F.q0.map(correct)
    F["differs"] = F.q != F.q0
    F["changed"] = F.fixed != F.q
    F["restored"] = F.fixed == F.q0
    for r in F[F.differs].sample(10, random_state=0).itertuples():
        print(f"[{r.source}/{r.task}/{r.cls}] fail: {r.q!r}\n   fixed: {r.fixed!r}\n   seed:  {r.q0!r}  restored={r.restored}")
    key = ["task", "source", "cls"]
    g = F.groupby(key)
    pd.set_option("display.width", 250)
    print(pd.DataFrame(dict(question_differs=g.differs.mean(), changed=g.changed.mean(), restored=g.restored.mean(),
                            restored_if_differs=F[F.differs].groupby(key).restored.mean())).mul(100).round(1).to_string())
    print("all:", {k: round(100 * F[k].mean(), 1) for k in ("differs", "changed", "restored")},
          "restored | differs:", round(100 * F[F.differs].restored.mean(), 1),
          "seed questions changed:", round(100 * (F.seed_fixed != F.q0).mean(), 1))
    print("seed questions the corrector changes:", sorted({(a, b) for a, b in zip(F.q0, F.seed_fixed) if a != b})[:10])
    miss = F[F.differs & ~F.restored]
    print("not restored (sample):")
    for r in miss.sample(min(12, len(miss)), random_state=1).itertuples():
        print(f"   {r.q!r} -> {r.fixed!r}   (seed {r.q0!r})")


# ---------------------------------------------------------------- GPU scoring

def main() -> None:
    import torch
    from mmb.sut.scorer import create_scorer
    F = failures()
    dates = ministral_dates()
    done = pd.read_csv(CSV) if CSV.exists() else pd.DataFrame(columns=["source"])
    for src in SUTS:
        if src in set(done.source):
            continue
        scorer = create_scorer(model_id=model_id(src), device="cuda")
        rows = []
        mine = [f for f in F if f["source"] == src]
        for i, f in enumerate(mine):
            run, cats = Path(f["run"]), tuple(f["cats"])
            t = cats.index(f["truth"])
            suffix = f["suffix"].format(categories=", ".join(cats))
            if src == "ministral":
                scorer.date = dates[(f["task"], f["item"])]
            r = dict(run=f["run"], task=f["task"], source=src, cls=f["cls"], truth=f["truth"])
            for inp, img_name, q in (("fail", "stage1_on.png", f["q"]), ("seed", "anchor_recon.png", f["q0"])):
                img = Image.open(run / img_name).convert("RGB")
                qc = correct(q)
                r[f"q_{inp}"], r[f"q_{inp}_fixed"], r[f"q_{inp}_changed"] = q, qc, qc != q
                for fix, (im, qq) in (("none", (img, q)), ("text", (img, qc)), ("image", (median(img), q)),
                                      ("both", (median(img), qc))):
                    with torch.no_grad():
                        lp = scorer.score_categories_sum_tensor(im, qq + suffix, cats)
                    lp = np.asarray(lp.float().cpu()).ravel()
                    r[f"g_{inp}_{fix}"] = margin(lp, t)
                    r[f"ans_{inp}_{fix}"] = cats[int(np.argmax(lp))]
                    r[f"ok_{inp}_{fix}"] = r[f"ans_{inp}_{fix}"] == f["truth"]
            rows.append(r)
            if i % 50 == 0:
                print(src, i, len(mine), flush=True)
        done = pd.concat([done, pd.DataFrame(rows)], ignore_index=True)
        done.to_csv(CSV, index=False)
        del scorer; gc.collect(); torch.cuda.empty_cache()
    print("done", len(done))
    as_bool = lambda s: s.astype(str).eq("True")
    rep = done[~as_bool(done.ok_fail_none)]      # failures that reproduce on the source model
    cols = [f"ok_{i}_{x}" for i in ("fail", "seed") for x in ("text", "image", "both")]
    print(rep.groupby(["task", "source", "cls"])[cols].agg(lambda s: 100 * as_bool(s).mean()).round(1).to_string())


if __name__ == "__main__":
    check() if "--check" in sys.argv else main()
