#!/usr/bin/env bash
# edge selector trained on b12 + the 1,499 unseen wells, their candidates scored by x09's own keep/drop model (strip_tab_x09own), misplaced wells left out
cd /workspace/rogii/work; X=/workspace/scratch/fx; DW=fw_own,fw_kept,fw_same,fw_bey,nw_bey,nw_hi,nw_same,zw_home,zw_strip,zw_bey,zw_in,zw_dz,zw_rel,nwin
EXTRA=$X/strip_tab_x09own WEXTRA=1 NEGW=0.4 STDONLY=1 DROPC=$DW SCUT=0.2 SUB_NDIGITS=1 FAM_SET=all MIN_PROB=0 BADW=$X/misplaced.txt LOG=$X/zsel.log bash cpu.sh 4 $X/strip_sel8.py $X/strip_tab5v $X/strip_z1 $X/strip_tab5v_t $X/strip_z1_t
export STHR=0.2; (SDIR=strip_z1 bash $X/krun4.sh Z1_20 0.02 0.18 8.5 0.5) & sleep 2; (SDIR=strip_z1 STHR=0.15 bash $X/krun4.sh Z1_15 0.02 0.18 8.5 0.5) & sleep 2; (SDIR=strip_y1 bash $X/krun4.sh Y1_20 0.02 0.18 8.5 0.5) & wait; echo "$(date -u +%H:%M:%S) ZSEL DONE"
