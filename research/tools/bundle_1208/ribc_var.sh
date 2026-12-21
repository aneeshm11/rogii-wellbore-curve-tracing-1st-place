# One held-out variant of the colour substitution: dump (options from the environment) -> pipeline -> controlled comparison.
# env: TAG (run = d10<TAG>_cst), DELAY (s), plus rib_dump options (TRANSPLANT, MERGE_U, C_NEW, C_MIN, U_MIN, U_PC, SUB_MODES), UF (fallback dir or empty)
set -uo pipefail
W=/workspace/rogii/work; B=/workspace/scratch/bundle; R=$W/runs; cd $W
SPEC=${SPEC:-r53_ribc}; TAG=${TAG:?}; O=$R/$SPEC/rib; PR=d10${TAG}_cst; UF=${UF:-}
say() { echo "$(date -u +%H:%M:%S) $*"; }
sleep ${DELAY:-0}
FAM_SET=all MIN_PROB=0 LOG=$W/logs/ribc_dump_${TAG}_val.log bash cpu.sh 8 $B/rib_dump.py $R/d10_cst/pred_fvall ${REGT:-$B/regions_val_d10.parquet} ${SPD:-$O/val_col} $R/$PR/pred_fvall $UF > /dev/null 2>&1; say "val dump: $(grep -v -i warn $W/logs/ribc_dump_${TAG}_val.log | tail -1 | cut -c1-380)"
PN=s20s_${PR%_cst} MEMBERS="$PR" ONLYVAL=1 bash /workspace/scratch/pkg/pipe_genN.sh > $W/logs/pipe_s20s_${PR%_cst}.log 2>&1; say "pipeline: $(grep -h 'held-out CV\|tau=0.35\]' $W/logs/pipe_s20s_${PR%_cst}.log | cut -c1-170 | tr '\n' ' ')"
V=s20s_${PR%_cst} SUBP=$R/$PR/pred_fvall/_sub.parquet bash $B/rib_ctrl.sh > $W/logs/ribc_ctrl_${TAG}.log 2>&1; grep -v -i warn $W/logs/ribc_ctrl_${TAG}.log | grep -A 12 "fitted on the substituted" | cut -c1-240
say "VARIANT $TAG DONE"
