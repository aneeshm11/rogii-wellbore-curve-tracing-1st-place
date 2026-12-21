#!/usr/bin/env bash
# fallback, 12-20 16:20 UTC: submit the file named in NEXT_SUB (first line: zip, second line: description); edit NEXT_SUB to swap the file, delete it to cancel.
X=/workspace/scratch/gpu2; T=$(date -d "2026-12-20 16:20:00 UTC" +%s); while [ $(date +%s) -lt $T ]; do sleep 5; done
[ -s $X/NEXT_SUB ] || { echo "$(date -u +%H:%M:%S) no NEXT_SUB: nothing submitted"; exit 0; }
bash $X/submit_one.sh "$(sed -n 1p $X/NEXT_SUB)" "$(sed -n 2p $X/NEXT_SUB)"
