#!/usr/bin/env bash
# submit one file and wait for its public score:  bash submit_one.sh <zip> "<description>"
set -uo pipefail
export KAGGLE_CONFIG_DIR=/workspace; K=/workspace/env/bin/kaggle; C=rogii-2-wellbore-curve-tracing
say() { echo "$(date -u '+%m-%d %H:%M:%S') $*"; }
[ -e /workspace/scratch/gpu2/RELEASE ] || { say "LOCKED: create the release file first"; exit 1; }
[ -s "$1" ] || { say "missing $1"; exit 1; }
say "submitting $1 ($(du -h "$1" | cut -f1))"
$K competitions submit -c $C -f "$1" -m "$2" 2>&1 | tail -2
end=$(( $(date +%s) + 3000 ))
while [ $(date +%s) -lt $end ]; do
  sleep 90
  r=$($K competitions submissions -c $C --csv 2>/dev/null | /workspace/env/bin/python -I -c "
import sys, csv
rows = list(csv.DictReader(sys.stdin))[:1]
print(' | '.join(f\"{x['description'][:40]} {x['status']} {x['publicScore']}\" for x in rows))")
  say "$r"; echo "$r" | grep -q -i "pending\|running" || break
done
say "SUBMIT DONE"
