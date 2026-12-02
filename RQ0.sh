#!/usr/bin/env bash
# RQ0: calibrate the image and text weights (w_img, w_txt) by binary search; see study/rq0/rq0.py for the rule.
# Every step runs MMBA image-only and text-only on the same 5 held-out inputs per task for all three models,
# summarises the runs (closest approach, OpenCLIP bigG cosine) and picks the next weights. Resumable: rerun to continue.
# Smoke test: RQ0_SMOKE=1 RQ0_ROOT=runs/RQ0_SMOKE RQ0_MAX_STEPS=2 ./RQ0.sh
# RQ0_REUSE_IMAGE=<root>: link image-only runs from any step of <root> with the same w_img (image runs depend only on
# w_img), e.g. to rerun only the text arm after a text-operator change.
# RQ0_IMAGE_ONLY=1 (+ RQ0_IMAGE_BASIS=cellrand RQ0_IMAGE_SNAP=1): the mirror, image runs only, w_img bisected on image realism.
# RQ0_TEXT_ONLY=1: no image runs at all; only w_txt is bisected (always RQ0_MAX_STEPS steps), image pairing in RQ0.ipynb.
# + RQ0_REFINE=n RQ0_REF_IMG_ROOT=<root> RQ0_REF_W_IMG=<w>: n more text steps bisecting w_txt in [1, RQ0_REFINE_HI=3] on
#   balance against the image runs at w in <root>; resumable after the realism steps (see study/rq0/rq0.py).
set -euo pipefail
cd "$(dirname "$0")"
export PYTHONPATH=. PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
PY=${PY:-python}
ROOT=${RQ0_ROOT:-runs/RQ0}
SMOKE=${RQ0_SMOKE:+--generations 2 --pop-size 6 --n-items 1}
mkdir -p "$ROOT"
exec > >(tee -a "$ROOT/rq0.log") 2>&1
echo "== RQ0 $(date -Is) git $(git rev-parse --short HEAD)$(git diff --quiet || echo -dirty)"

while :; do
  read -r done k w_img w_txt < <($PY study/rq0/rq0.py next | tail -1)
  if [[ $done == 1 ]]; then echo "== done: $(cat "$ROOT/decision.json")"; break; fi
  echo "== step $k: w_img=$w_img w_txt=$w_txt"
  S="$ROOT/step$k"
  $PY study/rq0/rq0.py configs "$k" "$w_img" "$w_txt" $SMOKE > /dev/null
  for ch in $([[ -n ${RQ0_TEXT_ONLY:-} ]] && echo text || { [[ -n ${RQ0_IMAGE_ONLY:-} ]] && echo image || echo image text; }); do
    if [[ $ch == image ]]; then w=$w_img key=w_img; else w=$w_txt key=w_txt; fi
    if [[ $ch == image && -n ${RQ0_REUSE_IMAGE:-} ]]; then
      src=$($PY -c "import json,glob,sys; m=[p.rsplit('/',1)[0] for p in sorted(glob.glob('$RQ0_REUSE_IMAGE/step*/weights.json')) if abs(json.load(open(p))['w_img'] - $w) < 1e-9]; print(m[0] if m else '')")
      if [[ -n $src ]]; then
        for d in "$src/runs"/*/*/image; do
          t="$S/runs/${d#"$src/runs/"}"; mkdir -p "$(dirname "$t")"; [[ -e $t ]] || ln -s "$(realpath "$d")" "$t"
        done
        echo "   image: reused $src"; continue
      fi
    fi
    prev=$((k - 1))
    # same weight as the previous step: the runs are identical (seed 0), link them instead of rerunning
    if (( prev >= 1 )) && $PY -c "import json,sys; sys.exit(abs(json.load(open('$ROOT/step$prev/weights.json'))['$key'] - $w) > 1e-9)"; then
      for d in "$ROOT/step$prev/runs"/*/*/"$ch"; do
        t="$S/runs/${d#"$ROOT/step$prev/runs/"}"; mkdir -p "$(dirname "$t")"; [[ -e $t ]] || ln -s "$(realpath "$d")" "$t"
      done
      echo "   $ch: reused step $prev"; continue
    fi
    for cfg in "$S"/configs/*__"$ch".yaml; do
      echo "   run $cfg"
      for try in 1 2 3; do $PY run.py "$cfg" --resume && break; echo "   crash (exit $?), resuming ($try/3)"; [ $try = 3 ] && exit 1; done
    done
  done
  $PY study/rq0/rq0.py summarise "$k"
done
