# Test side of the combined variant F -> submission file.
#   dump: colour geometry transplanted in rgb / rgba wells, first-specialist strands replacing candidates elsewhere (palette, regions without exact colours)
#   -> full single pipeline -> hybrid tables -> five-model fusion + fill -> file
set -uo pipefail
W=/workspace/rogii/work; B=/workspace/scratch/bundle; R=$W/runs; K=/workspace/scratch/pkg; cd $W
TAG=${TAG:-r53f}; PR=d10${TAG}_cst; NAME=${NAME:?}; O=$R/r53_ribc/rib
say() { echo "$(date -u +%H:%M:%S) $*"; }
until [ -e $O/test_col/DONE ]; do sleep 10; done
TRANSPLANT=1 TR_MODES=rgb,rgba C_NEW=2.0 U_PC=0.3 SUB_MODES=rgb,rgba,pal FAM_SET=all MIN_PROB=0 LOG=$W/logs/ribc_dump_${TAG}_test.log bash cpu.sh 8 $B/rib_dump.py $R/d10_cst/pred_ftest $B/regions_test_d10.parquet $O/test_col $R/$PR/pred_ftest $R/r51_rib/rib/test > /dev/null 2>&1; say "test dump: $(grep -v -i warn $W/logs/ribc_dump_${TAG}_test.log | tail -1 | cut -c1-380)"
PN=s20s_${PR%_cst} MEMBERS="$PR" bash /workspace/scratch/pkg/pipe_genN.sh > $W/logs/pipe_s20s_${PR%_cst}_full.log 2>&1; say "single pipeline: $(tail -1 $W/logs/pipe_s20s_${PR%_cst}_full.log | cut -c1-120)"
CUDA_VISIBLE_DEVICES="" /workspace/env/bin/python $B/mk_hybrid.py s20s_${PR%_cst} $PR 2>&1 | grep -v -i warn
{ echo "# name|val_dir|val_table|val_col|test_dir|test_table|test_col|weight"; echo "${PR%_cst}h|$R/merged/s20s_${PR%_cst}/val|cands_s2h.parquet|s2|$R/merged/s20s_${PR%_cst}/test|cands_s2h.parquet|s2|2"; for m in s15s_d11 s15s_d12 s17s_e21 s17s_e22; do echo "$m|$R/merged/$m/val|cands_s2.parquet|s2|$R/merged/$m/test|cands_s2.parquet|s2|1"; done; } > $K/mf_$NAME.txt
NAME=$NAME MF=$K/mf_$NAME.txt TAU=0.35 FILL=1 bash $K/fuse_final.sh; grep -E "^\[" $W/logs/fs_$NAME.log | cut -c1-200
say "SUBMISSION FILE $NAME DONE"
