#!/bin/bash
# Isolated-witness triage: six sut x task processes, one after another. Resumable: bash study/triage_more/witness_queue.sh
cd "$(dirname "$0")/../.." || exit 1
mkdir -p runs/RQ1/analysis/triage_witness
for c in qwen__imagenet internvl__imagenet ministral__imagenet qwen__pope internvl__pope ministral__pope; do
  echo "=== $(date) start $c"
  PYTHONPATH=. taskset -c 0-3,8-31 ../.venv/bin/python study/triage_more/witness.py --only $c >> runs/RQ1/analysis/triage_witness/$c.log 2>&1
  echo "=== $(date) end $c exit $?"
done
