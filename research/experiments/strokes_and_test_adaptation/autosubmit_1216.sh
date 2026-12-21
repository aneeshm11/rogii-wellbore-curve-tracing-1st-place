#!/usr/bin/env bash
# Checked automatic uploads for 2026-12-16 (5 slots): final candidates and the stroke-budget probe. Board 12-15: round-1 five K3.5
# 0.9118, K4.2 0.9120; t + x (10) K4.2 0.9123; s52a1 (round-1 five + d10x, K3.5) 0.9128 = best public. Size limit raised to 13 GB (K5).
#   00:00  A  s62K   = s62_txmn_pm_j256_K42   t + x + m + n (20, seed-averaged), K4.2      -> robust final candidate
#          B  s52a1K = s52a_1_pm_j256_K42     round-1 five + d10x at K4.2                   -> all-in candidate
#          C  s52a5K5= s52a_5_pm_j256_K50     t + x (10) at K5 (~12.4 GB)                   -> stroke budget / size probe (vs 0.9123)
#          D  s62    = s62_txmn_pm_j256       t + x + m + n (20), K3.5                      -> K at 20 members
#   ~00:40 E  K5 helped (C >= 0.9123): s62_txmn_pm_j256_K50, else s63_txm_pm_j256_K42 (t + x + m, 15, K4.2)
# Every file must pass its manifest check (1000 wells, 0 errors, raw <= 11.5 GB, base frame identical). Errored uploads do not count.
set -uo pipefail
export KAGGLE_CONFIG_DIR=/workspace
S=/workspace/rogii/subs; LOGF=/workspace/rogii/progress/research_log.md
PY=/workspace/env/bin/python; KG=/workspace/env/bin/kaggle; C=rogii-2-wellbore-curve-tracing
say() { echo "$(date -u '+%Y-%m-%d %H:%M:%S') $*"; }
declare -A SENT=()
check() { $PY -I -c "
import json; m = json.load(open('$S/$1/manifest.json'))
ok = (not m.get('errors')) and m.get('wells') == 1000 and m.get('raw_bytes', 1e12) <= 13.0e9 and str(m.get('base_identity', '8/8')).startswith('8/8')
print('ok' if ok else 'bad', round(m.get('raw_bytes', 0) / 1e9, 2), 'GB', m.get('md5', '')[:8])"; }
subs_csv() { timeout 120 $KG competitions submissions -c $C -v 2>/dev/null; }
score() { subs_csv | $PY -I -c "
import csv, sys
for r in csv.DictReader(sys.stdin):
    if r['description'].startswith('$1:'):
        st = r['status']; print(r['publicScore'] if 'COMPLETE' in st else ('ERROR' if 'ERROR' in st else 'PENDING')); break"; }
used_today() { subs_csv | $PY -I -c "
import csv, sys
print(sum(1 for r in csv.DictReader(sys.stdin) if r['date'].startswith('2026-12-16') and 'ERROR' not in r['status']))"; }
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
until [ "$(date -u +%Y%m%d)" -ge 20261216 ]; do sleep 30; done
say "slots of 12-16 open"
END=$(date -u -d "2026-12-16 23:00" +%s)
wait_built s62_txmn_pm_j256_K42 $(( $(date +%s) + 14400 )) && \
  submit s62_txmn_pm_j256_K42 s62K "round-1 + x + m + n = 20 test-adapted members (round-1 recipe, 4 seed sets), per-mode (1-bit from s24); strokes K4.2 j256"
wait_built s52a_1_pm_j256_K42 $(( $(date +%s) + 3600 )) && \
  submit s52a_1_pm_j256_K42 s52a1K "round-1 five + d10x replicate (= s52a1, public 0.9128) at stroke budget K4.2 j256"
wait_built s52a_5_pm_j256_K50 $(( $(date +%s) + 3600 )) && \
  submit s52a_5_pm_j256_K50 s52a5K5 "round-1 five + x chain (10) at stroke budget K5.0 j256 (~12.4 GB raw: size probe)"
wait_built s62_txmn_pm_j256 $(( $(date +%s) + 14400 )) && \
  submit s62_txmn_pm_j256 s62 "round-1 + x + m + n = 20 test-adapted members, per-mode (1-bit from s24); strokes K3.5 j256"
c=""; e=$(( $(date +%s) + 5400 ))
while [ $(date +%s) -lt $e ]; do c=$(score s52a5K5); case "$c" in PENDING|"") sleep 120;; *) break;; esac; done
say "K5 probe s52a5K5 = $c (t + x K4.2 = 0.9123)"; echo "- $(date -u '+%m-%d %H:%M') K5 probe s52a5K5 = $c (t + x K4.2 0.9123)" >> $LOGF
if $PY -I -c "import sys; c = '$c'; sys.exit(0 if c.replace('.', '', 1).isdigit() and float(c) >= 0.9123 else 1)"; then
  wait_built s62_txmn_pm_j256_K50 $END && submit s62_txmn_pm_j256_K50 s62K5 "round-1 + x + m + n = 20 members, per-mode; strokes K5.0 j256"
else
  wait_built s63_txm_pm_j256_K42 $END && submit s63_txm_pm_j256_K42 s63K "round-1 + x + m = 15 test-adapted members, per-mode; strokes K4.2 j256"
fi
until [ $(date +%s) -ge $END ]; do sleep 60; done
n=0
for item in "s63_txm_pm_j256_K42|s63Kf" "s62_txmn_pm_j256_K50|s62K5f" "s57_txz_pm_j256_K42|s57Kf" "s56a_5_pm_j256|s56a5f"; do
  u=$(used_today); [ -n "$u" ] && [ "$u" -ge 5 ] && break
  d=${item%%|*}; tag=${item#*|}
  submit $d $tag "fallback upload: $d" && n=$((n+1))
done
say "fallback uploads: $n; used today: $(used_today)"
say "AUTOSUBMIT 1216 DONE"
