# Remaining CPU steps of the colour chain, variant A (partner strands from the colour model's own unfiltered pass)
set -uo pipefail
W=/workspace/rogii/work; B=/workspace/scratch/bundle; R=$W/runs; cd $W; O=$R/r53_ribc/rib; PR=d10r53_cst
say() { echo "$(date -u +%H:%M:%S) $*"; }
MERGE_U=1 SUB_MODES=rgb,rgba,pal FAM_SET=all MIN_PROB=0 LOG=$W/logs/ribc_dump_r53_val.log bash cpu.sh 8 $B/rib_dump.py $R/d10_cst/pred_fvall $B/regions_val_d10.parquet $O/val_col $R/$PR/pred_fvall $O/val > /dev/null 2>&1; say "val dump: $(grep -v -i warn $W/logs/ribc_dump_r53_val.log | tail -1 | cut -c1-330)"
PN=s20s_${PR%_cst} MEMBERS="$PR" ONLYVAL=1 bash /workspace/scratch/pkg/pipe_genN.sh > $W/logs/pipe_s20s_${PR%_cst}.log 2>&1; say "pipeline: $(grep -h 'held-out CV\|tau=0.35\]' $W/logs/pipe_s20s_${PR%_cst}.log | cut -c1-170 | tr '\n' ' ')"
V=s20s_${PR%_cst} SUBP=$R/$PR/pred_fvall/_sub.parquet bash $B/rib_ctrl.sh > $W/logs/ribc_ctrl_r53.log 2>&1; grep -v -i warn $W/logs/ribc_ctrl_r53.log | grep -A 9 "fitted on the substituted" | cut -c1-240
say "VARIANT A DONE"
