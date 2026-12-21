#!/usr/bin/env bash
# Checked automatic uploads for 2026-12-15 (5 slots): whole-chain reads (board noise for member changes is +-0.0007-0.0010, so a
# lever needs ~0.001+ at chain level) and the two final candidates. Reference: s43b = round-1 five, K3.5 = 0.9118.
#   00:00  A  s52x5  = s52_x5_pm_j256           x chain alone (5 replicates of round 1, new seeds)  -> does round 1 reproduce?
#          C  s52a5K = s52a_5_pm_j256_K42       round-1 five + x chain (10), K4.2                    -> robust final candidate
#   ~00:00 B  s54z5  = s54_z5_pm_j256           z chain alone (targeted adaptation)                  -> vs A: targeting
#   ~01:30 D  s56a5K = s56a_5_pm_j256_K42       round-1 five + g chain (10), K4.2                    -> candidate (g adds +0.05 on b12)
#   ~09:00 E  s56g5  = s56_g5_pm_j256           g chain alone (round-1 recipe at half the dose)      -> vs A: dose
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
print(sum(1 for r in csv.DictReader(sys.stdin) if r['date'].startswith('2026-12-15') and 'ERROR' not in r['status']))"; }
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
until [ "$(date -u +%Y%m%d)" -ge 20261215 ]; do sleep 30; done
say "slots of 12-15 open"
END=$(date -u -d "2026-12-15 23:00" +%s)
wait_built s52_x5_pm_j256 $(( $(date +%s) + 7200 )) && \
  submit s52_x5_pm_j256 s52x5 "x chain alone: 5 replicates of the round-1 test-focused members (new seeds), per-mode (1-bit from s24); strokes K3.5 j256"
wait_built s52a_5_pm_j256_K42 $(( $(date +%s) + 7200 )) && \
  submit s52a_5_pm_j256_K42 s52a5K "round-1 five + x chain = 10 test-adapted members, per-mode (1-bit from s24); strokes K4.2 j256"
wait_built s54_z5_pm_j256 $(( $(date +%s) + 14400 )) && \
  submit s54_z5_pm_j256 s54z5 "z chain alone: adaptation targeted at unfamiliar test wells (x4), per-mode (1-bit from s24); strokes K3.5 j256"
wait_built s56_g5_pm_j256 $(( $(date +%s) + 21600 )) && \
  submit s56_g5_pm_j256 s56g5 "g chain alone: round-1 recipe at half the dose (4k steps), per-mode (1-bit from s24); strokes K3.5 j256"
wait_built s56a_5_pm_j256_K42 $END && \
  submit s56a_5_pm_j256_K42 s56a5K "round-1 five + g chain (half dose) = 10 test-adapted members, per-mode (1-bit from s24); strokes K4.2 j256"
until [ $(date +%s) -ge $END ]; do sleep 60; done
n=0
for item in "s57_txz_pm_j256_K42|s57K" "s57_txz_pm_j256|s57" "s52a_5_pm_j256|s52a5" "s54a_5_pm_j256|s54a5" "s56a_5_pm_j256|s56a5" "s54a_3_pm_j256|s54a3"; do
  u=$(used_today); [ -n "$u" ] && [ "$u" -ge 5 ] && break
  d=${item%%|*}; tag=${item#*|}
  submit $d $tag "fallback upload: $d" && n=$((n+1))
done
say "fallback uploads: $n; used today: $(used_today)"
say "AUTOSUBMIT 1215 DONE"
