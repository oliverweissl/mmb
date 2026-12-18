#!/usr/bin/env bash
# Build the double-blind review copy of this repository in TARGET (for anonymous.4open.science / the HotCRP supplement).
#   bash scripts/anonymize_package.sh <target-dir>
# 1. git archive of HEAD (tracked files only: no runs/, AGENTS.md, CLAUDE.md, .seedbank/, study/rq3/);
# 2. LICENSE copyright holder -> "Anonymous Authors";
# 3. adds the analysis-level run data (about 10 MB) from which every table, figure and in-text number is recomputed on
#    the CPU: RQ1 configs, per-run summaries and analysis CSV/JSON; RQ1_RANDOM configs and analysis; the RQ0 roots used by
#    analysis/rq0.py (step summaries only). No seed images (runs/*/seeds: ImageNet / COCO, not redistributed), no PNGs or
#    parquet search logs;
# 4. replaces /home/oliver with ~ in every json/log/yaml/csv of the copy;
# 5. lists any remaining identifying term (exit 1 if one is found).
# The anonymizer's replace list (oliverweissl, Weissl, weissl, the e-mail, smoo) still applies on top.
set -euo pipefail
cd "$(dirname "$0")/.."
TARGET=${1:?usage: $0 <target-dir>}
if [[ -e $TARGET && -n $(ls -A "$TARGET" 2>/dev/null) ]]; then
  echo "target $TARGET exists and is not empty" >&2; exit 1
fi
mkdir -p "$TARGET"

git archive --format=tar HEAD | tar -x -C "$TARGET"
rm -rf "$TARGET/study/rq3"
sed -i -E 's/^Copyright \(c\) ([0-9]+) .*/Copyright (c) \1 Anonymous Authors/' "$TARGET/LICENSE"

copy() {   # copy existing files (globs expanded by the caller) to the same relative path in TARGET
  for f in "$@"; do
    [[ -f $f ]] || continue
    mkdir -p "$TARGET/$(dirname "$f")"
    cp "$f" "$TARGET/$f"
  done
}
shopt -s nullglob
copy runs/RQ1/configs/*.yaml runs/RQ1/selection.csv runs/RQ1/summary.csv runs/RQ1/strengths.csv \
     runs/RQ1/analysis/*.csv runs/RQ1/analysis/*.json
copy runs/RQ1_RANDOM/configs/*.yaml runs/RQ1_RANDOM/analysis/*.csv
for root in runs/RQ0_CELLSNAP runs/RQ0_ORTHO; do
  copy "$root"/steps.csv "$root"/decision.json "$root"/bf01*.csv "$root"/step*/runs.csv "$root"/step*/weights.json
done
copy runs/RQ0_ANALYSIS/*.csv

find "$TARGET" -type f \( -name '*.json' -o -name '*.log' -o -name '*.yaml' -o -name '*.yml' -o -name '*.csv' \) \
  -exec sed -i 's#/home/oliver#~#g' {} +

echo "review copy: $TARGET ($(du -sh "$TARGET" | cut -f1))"
if grep -rIniE 'oliver|weissl|/home/' "$TARGET" | head -20; then
  echo "identifying terms remain (above): clean them or add them to the anonymizer's replace list" >&2
  exit 1
fi
echo "no identifying terms found"
