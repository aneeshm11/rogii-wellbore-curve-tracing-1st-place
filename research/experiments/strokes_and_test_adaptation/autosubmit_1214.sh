#!/usr/bin/env bash
# Checked automatic uploads for 2026-12-14 (5 slots), after the 12-13 pivot (round 2 dropped: one member swapped in cost -0.28 pt
# on held-out, all non-1-bit modes down). A, C, D, E share s43b's settings except where noted (1-bit from s24, K3.5 j256):
#   00:00  A  s50u  = s50_d10u_pm_j256    round-1 fusion with d10u (round 2) for d10t   (vs s43b 0.9118: hidden test-side gain?)
#          B  s46   = s46_tf5_pm_j256_K42 round-1 per-mode at K4.2, 10.45 GB raw        (vs s43b: stroke budget + size probe)
#          C  s52a1 = s52a_1_pm_j256      round-1 five + d10x (replicate, new seed)     (vs s43b: one more member)
#          D  s53a1 = s53a_1_pm_j256      round-1 five + d10y (one round, round-1-fusion labels) (vs C: x replicate vs y member)
#   ~01:15 E  s52a3 = s52a_3_pm_j256      round-1 five + d10x, d12x, d11x (8 members)  (vs C: more members)
#   23:00  fallback: while fewer than 5 non-error submissions today, the first built unsent file of a fixed list.
# Every file must pass its manifest check (1000 wells, 0 errors, raw <= 11.5 GB, base frame identical). Errored uploads do not count.
set -uo pipefail
export KAGGLE_CONFIG_DIR=/workspace
S=/workspace/rogii/subs; LOGF=/workspace/rogii/progress/research_log.md
PY=/workspace/env/bin/python; KG=/workspace/env/bin/kaggle; C=rogii-2-wellbore-curve-tracing
say() { echo "$(date -u '+%Y-%m-%d %H:%M:%S') $*"; }
declare -A SENT=()
check() { $PY -I -c "
import json; m = json.load(open('$S/$1/manifest.json'))
ok = (not m.get('errors')) and m.get('wells') == 1000 and m.get('raw_bytes', 1e12) <= 11.5e9 and str(m.get('base_identity', '8/8')).startswith('8/8')
print('ok' if ok else 'bad', round(m.get('raw_bytes', 0) / 1e9, 2), 'GB', m.get('md5', '')[:8])"; }
subs_csv() { timeout 120 $KG competitions submissions -c $C -v 2>/dev/null; }
score() { subs_csv | $PY -I -c "
import csv, sys
for r in csv.DictReader(sys.stdin):
    if r['description'].startswith('$1:'):
        st = r['status']; print(r['publicScore'] if 'COMPLETE' in st else ('ERROR' if 'ERROR' in st else 'PENDING')); break"; }
used_today() { subs_csv | $PY -I -c "
import csv, sys
print(sum(1 for r in csv.DictReader(sys.stdin) if r['date'].startswith('2026-12-14') and 'ERROR' not in r['status']))"; }
submit() {  # <dir> <tag> <message>
  local d=$1 tag=$2 msg=$3 ok out
  [ -n "${SENT[$d]:-}" ] && return 1
  [ -e $S/$d/manifest.json ] || return 1
  ok=$(check $d)
  case "$ok" in ok*) ;; *) say "REFUSED $d: manifest check $ok"; SENT[$d]=refused; return 1;; esac
  for try in 1 2; do
    out=$(timeout 1800 $KG competitions submit -c $C -f $S/$d/submission.csv.zip -m "$tag: $msg" 2>&1 | tail -2 | tr '\n' ' ')
    if echo "$out" | grep -q "Successfully"; then
      SENT[$d]=$tag; say "SUBMITTED $d as $tag ($ok)"
      echo "- $(date -u '+%m-%d %H:%M') auto-submitted $tag = $d ($ok)" >> $LOGF; return 0
    fi
    say "upload of $d failed (try $try): ${out:0:200}"; sleep 300
  done
  SENT[$d]=failed; return 1
}
wait_built() { until [ -e $S/$1/manifest.json ] || [ $(date +%s) -ge $2 ]; do sleep 60; done; [ -e $S/$1/manifest.json ]; }
until [ "$(date -u +%Y%m%d)" -ge 20261214 ]; do sleep 30; done
say "slots of 12-14 open"
END=$(date -u -d "2026-12-14 23:00" +%s)
submit s50_d10u_pm_j256 s50u "round-1 5-member fusion with d10u (round-2 test-focused, bundle-treated) for d10t, per-mode (1-bit from s24); strokes K3.5 j256"
submit s46_tf5_pm_j256_K42 s46 "round-1 5-member per-mode (= s43b) at stroke budget K4.2 j256 - 10.45 GB raw (size probe)"
wait_built s52a_1_pm_j256 $(( $(date +%s) + 3600 )) && \
  submit s52a_1_pm_j256 s52a1 "round-1 5 members + d10x (round-1 recipe, new seed) = 6 test-adapted members, per-mode (1-bit from s24); strokes K3.5 j256"
wait_built s53a_1_pm_j256 $(( $(date +%s) + 7200 )) && \
  submit s53a_1_pm_j256 s53a1 "round-1 5 members + d10y (one round from d10_cst on round-1-fusion labels) = 6 test-adapted members, per-mode (1-bit from s24); strokes K3.5 j256"
a=""; b=""; e=$(( $(date +%s) + 5400 ))
while [ $(date +%s) -lt $e ]; do
  a=$(score s50u); b=$(score s46)
  case "$a $b" in *PENDING*) sleep 120;; *) [ -n "$a" ] && [ -n "$b" ] && break; sleep 120;; esac
done
K42=0; $PY -I -c "import sys; b = '$b'; sys.exit(0 if b.replace('.', '', 1).isdigit() and float(b) >= 0.9116 else 1)" && K42=1
say "readings: s50u=$a s46=$b s52a1=$(score s52a1) s53a1=$(score s53a1) (s43b 0.9118) -> K4.2 later: $K42"
echo "- $(date -u '+%m-%d %H:%M') readings: s50u $a, s46 $b, s52a1 $(score s52a1), s53a1 $(score s53a1) (s43b 0.9118) -> K4.2 later: $K42" >> $LOGF
wait_built s52a_3_pm_j256 $END && \
  submit s52a_3_pm_j256 s52a3 "round-1 5 members + d10x, d12x, d11x replicates = 8 test-adapted members, per-mode (1-bit from s24); strokes K3.5 j256"
until [ $(date +%s) -ge $END ]; do sleep 60; done
n=0
for item in "s52a_5_pm_j256|s52a5" "s52a_5_pm_j256_K42|s52a5g" "s53a_3_pm_j256|s53a3" "s52_x5_pm_j256|s52x5" "s53a_1_pm_j256|s53a1f" "s52a_1_pm_j256|s52a1f"; do
  u=$(used_today); [ -n "$u" ] && [ "$u" -ge 5 ] && break
  d=${item%%|*}; tag=${item#*|}
  submit $d $tag "fallback upload: $d" && n=$((n+1))
done
say "fallback uploads: $n; used today: $(used_today)"
say "AUTOSUBMIT 1214 DONE"
