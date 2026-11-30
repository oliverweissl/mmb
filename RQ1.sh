#!/usr/bin/env bash
# RQ1-RQ3 runs: MMBA stage 1 (search + common-scale bisection to the boundary pair) and stage 2 (isolation: part-alone
# class, per-part bisection to the minimal witness) for 3 SUTs x 2 tasks; see study/rq1/rq1.py. Resumable: rerun.
# Seed inputs: study/seeds/inputs.csv (192 per task); RQ1_ITEMS=<file> (item ids) runs a subset.
# Smoke test: RQ1_SMOKE=1 ./RQ1.sh (2 generations x 6, one input per task, root runs/RQ1_SMOKE)
set -euo pipefail
cd "$(dirname "$0")"
export PYTHONPATH=. PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
PY=${PY:-python}
if [[ -n ${RQ1_SMOKE:-} ]]; then
  export RQ1_ROOT=${RQ1_ROOT:-runs/RQ1_SMOKE}
  ARGS=(--generations 2 --pop-size 6 --n-imagenet 1 --n-pope 1)
else
  ARGS=()
fi
ROOT=${RQ1_ROOT:-runs/RQ1}
[[ -n ${RQ1_ITEMS:-} ]] && ARGS+=(--items "$RQ1_ITEMS")
mkdir -p "$ROOT"
exec > >(tee -a "$ROOT/rq1.log") 2>&1
echo "== RQ1 $(date -Is) git $(git rev-parse --short HEAD)$(git diff --quiet || echo -dirty)"

$PY study/rq1/rq1.py configs "${ARGS[@]}"
for cfg in "$ROOT"/configs/*.yaml; do
  echo "== run $cfg"
  for try in 1 2 3; do $PY run.py "$cfg" --resume && break; echo "   crash (exit $?), resuming ($try/3)"; [ $try = 3 ] && exit 1; done
done
$PY study/rq1/rq1.py summarise
