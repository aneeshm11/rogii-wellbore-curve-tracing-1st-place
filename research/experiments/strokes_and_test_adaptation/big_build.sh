#!/usr/bin/env bash
# Large test-adapted fusion from whole chains (12-14):  big_build.sh <name> "<chains>" "<K list>"
#   chains: t (round 1), x (replicates), y (one round, round-1-fusion labels), z (targeted), g (half dose)
# Every chain contributes its five members; default weights (d10 family 2, others 1) keep each family's share when all chains are
# complete. Waits until every member's merged test table exists; held-out, test side, per-mode files (1-bit from s24, j256) per K.
set -uo pipefail
NAME=$1; CHAINS=$2; KS=${3:-"3.5 4.2"}
W=/workspace/rogii/work; cd $W; R=$W/runs; K=/workspace/scratch/pkg; G=/workspace/scratch/g1
say() { echo "$(date -u +%H:%M:%S) $*"; }
declare -A PRE=([t]=s28s [x]=s52s [y]=s53s [z]=s54s [g]=s56s [m]=s60s [n]=s61s [k]=s59s [q]=s58s)
members() {  # <chain> -> "geo_name:geo_dir mem1 mem2 mem3 mem4"
  local c=$1 p=${PRE[$1]}
  if [ "$c" = t ]; then echo "d10tr53fh:s28s_d10tr53f s27s_d11h s28s_d12t s28s_g31t s28s_e22t"
  else echo "d10${c}r53fh:${p}_d10${c}r53f ${p}_d11${c} ${p}_d12${c} ${p}_g31${c} ${p}_e22${c}"; fi
}
dirs=""; for c in $CHAINS; do for m in $(members $c); do dirs="$dirs ${m#*:}"; done; done
until ok=1; for d in $dirs; do [ -e $R/merged/$d/test/cands_s2.parquet ] || [ -e $R/merged/$d/test/cands_s2h.parquet ] || ok=0; done; [ $ok = 1 ]; do sleep 120; done
f=$K/mf_$NAME.txt; echo "# name|val_dir|val_table|val_col|test_dir|test_table|test_col|weight" > $f
for c in $CHAINS; do
  set -- $(members $c)
  g=$1; shift
  echo "${g%%:*}|$R/merged/${g#*:}/val|cands_s2h.parquet|s2|$R/merged/${g#*:}/test|cands_s2h.parquet|s2|2" >> $f
  for d in "$@"; do echo "$d|$R/merged/$d/val|cands_s2.parquet|s2|$R/merged/$d/test|cands_s2.parquet|s2|1" >> $f; done
done
say "$NAME: $(grep -c -v '^#' $f) members from chains [$CHAINS]"
NAME=$NAME MF=$f TAU=0.35 ONLYVAL=1 bash $K/fuse_final.sh > $W/logs/fz_$NAME.log 2>&1
say "fusion $NAME (held-out): $(grep -h -E '^\[fused\]' $W/logs/fs_$NAME.log | cut -c1-200)"
NAME=${NAME}_t MF=$f TAU=0.35 FILL=1 SKIPVAL=1 bash $K/fuse_final.sh > $W/logs/fz_${NAME}_t.log 2>&1
for kk in $KS; do
  tag=$(echo ${NAME}_K${kk} | tr -d '.'); Z=/workspace/scratch/fs/${NAME}_t
  S="{\"tag\":\"$tag\",\"kind\":\"infl\",\"rows\":\"sweep\",\"dend\":16,\"xmargin\":16,\"a_mode\":\"aw\",\"a_max\":16,\"auto_K\":true,\"pick\":\"widest\",\"dot_len\":400,\"stroke_nd\":0,\"max_dot\":2000,\"K\":$kk,\"wgam\":1.0,\"dec\":{\"max_jump\":256.0,\"max_gap\":8}}"
  out=${NAME}_pm_j256; [ "$kk" != "3.5" ] && out=${out}_K$(echo $kk | tr -d '.')
  BT_ALT_MODES=rgb,rgba,pal,gray BT_ALT_PRED=$Z/mtest/d BT_ALT_TABLE=$Z/mtest/d/fusedf.parquet BT_ALT_COL=f SUB_NDIGITS=1 FAM_SET=all MIN_PROB=0 \
    LOG=$G/build_$tag.log bash cpu.sh 8 $G/build_test.py "$S" /workspace/rogii/subs/$out
  say "file $out: $(grep -v -i warn $G/build_$tag.log | grep -E 'md5|differs|Traceback' | tail -1 | cut -c1-200)"
done
say "BIG BUILD $NAME DONE"
