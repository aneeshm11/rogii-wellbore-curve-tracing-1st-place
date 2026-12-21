# Variant B of the colour substitution: unfiltered partner strands (and the fallback for regions without exact colours)
# from the FIRST specialist r51 instead of the colour model's own unfiltered pass.
set -uo pipefail
W=/workspace/rogii/work; B=/workspace/scratch/bundle; R=$W/runs; cd $W
SPEC=${SPEC:-r53_ribc}; TAG=${TAG:-r53b}; O=$R/$SPEC/rib; PR=d10${TAG}_cst; UF=${UF:-$R/r51_rib/rib/val}
say() { echo "$(date -u +%H:%M:%S) $*"; }
until [ -e $O/val_col/DONE ]; do sleep 10; done; sleep ${DELAY:-200}
MERGE_U=1 SUB_MODES=rgb,rgba,pal FAM_SET=all MIN_PROB=0 LOG=$W/logs/ribc_dump_${TAG}_val.log bash cpu.sh 8 $B/rib_dump.py $R/d10_cst/pred_fvall $B/regions_val_d10.parquet $O/val_col $R/$PR/pred_fvall $UF > /dev/null 2>&1; say "val dump: $(grep -v -i warn $W/logs/ribc_dump_${TAG}_val.log | tail -1 | cut -c1-330)"
PN=s20s_${PR%_cst} MEMBERS="$PR" ONLYVAL=1 bash /workspace/scratch/pkg/pipe_genN.sh > $W/logs/pipe_s20s_${PR%_cst}.log 2>&1; say "pipeline: $(grep -h 'held-out CV\|tau=0.35\]' $W/logs/pipe_s20s_${PR%_cst}.log | cut -c1-170 | tr '\n' ' ')"
V=s20s_${PR%_cst} SUBP=$R/$PR/pred_fvall/_sub.parquet bash $B/rib_ctrl.sh > $W/logs/ribc_ctrl_${TAG}.log 2>&1; grep -v -i warn $W/logs/ribc_ctrl_${TAG}.log | grep -A 9 "fitted on the substituted" | cut -c1-240
say "VARIANT $TAG DONE"
