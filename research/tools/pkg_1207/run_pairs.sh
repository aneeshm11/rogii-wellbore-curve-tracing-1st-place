cd /workspace/rogii/work
PN=chk_c04_c05 MEMBERS="c04_st c05_st" ONLYVAL=1 bash /workspace/scratch/pkg/pipe_genN.sh > /workspace/rogii/work/logs/pipe_chk_c04_c05.log 2>&1 &
sleep 150
PN=chk_c03_c05 MEMBERS="c03_long c05_st" ONLYVAL=1 bash /workspace/scratch/pkg/pipe_genN.sh > /workspace/rogii/work/logs/pipe_chk_c03_c05.log 2>&1 &
sleep 150
PN=chk_c04_c03 MEMBERS="c04_st c03_long" ONLYVAL=1 bash /workspace/scratch/pkg/pipe_genN.sh > /workspace/rogii/work/logs/pipe_chk_c04_c03.log 2>&1 &
wait; echo "PAIRS DONE"
