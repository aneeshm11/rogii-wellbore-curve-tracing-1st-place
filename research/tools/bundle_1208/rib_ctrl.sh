# Controlled comparison base (s13s_d10) vs a substituted single pipeline: ONE fold assignment, official metric.
# env: V = merged name of the variant (e.g. s20s_d10r51), SUBP = its _sub.parquet (wells with substitutions)
set -uo pipefail
W=/workspace/rogii/work; G=/workspace/scratch/geo; R=$W/runs/merged; cd $W; V=${V:?}
FAM_SET=all MIN_PROB=0 DEC_JSON='{"wide":4.0,"sx":0,"sy":0}' LOG=$W/logs/rib_ctrl_$V.log CTRL_BASE_OUT=$G/ctrl_base_$V.parquet bash cpu.sh 10 $G/seam_ctrl.py $V
ev() { SUB_NDIGITS=1 FAM_SET=all MIN_PROB=0 LOG=$W/logs/rib_ctrl_ev_${V}_$4.log bash cpu.sh 8 tools/dec_eval.py $R/$1/val $G/$2.parquet $3 0.35 "ctrl_$1_$3"; }
: > $W/logs/rib_ctrl_ev_${V}_a.log; : > $W/logs/rib_ctrl_ev_${V}_b.log; : > $W/logs/rib_ctrl_ev_${V}_c.log
( SUB_NDIGITS=1 FAM_SET=all MIN_PROB=0 LOG=$W/logs/rib_ctrl_ev_${V}_a.log bash cpu.sh 8 tools/dec_eval.py $R/s13s_d10/val $G/ctrl_base_$V.parquet s0 0.35 "ctrl_base_${V}_s0" ) & ( ev $V ctrl_$V sA b ) & ( ev $V ctrl_$V sB c ) & wait
grep -h "mean\|reweighted" $W/logs/rib_ctrl_ev_${V}_a.log $W/logs/rib_ctrl_ev_${V}_b.log $W/logs/rib_ctrl_ev_${V}_c.log | grep -v -i warn | cut -c1-220
D=/workspace/scratch/dec; B=/workspace/scratch/bundle
echo "--- fitted on the substituted table (sB) against the base (s0)"; CUDA_VISIBLE_DEVICES="" /workspace/env/bin/python $B/rib_pair.py $D/ctrl_base_${V}_s0_0.35.parquet $D/ctrl_${V}_sB_0.35.parquet ${SUBP:-} 2>&1 | grep -v -i warn
echo "--- base models applied to the substituted candidates (sA) against the base (s0)"; CUDA_VISIBLE_DEVICES="" /workspace/env/bin/python $B/rib_pair.py $D/ctrl_base_${V}_s0_0.35.parquet $D/ctrl_${V}_sA_0.35.parquet ${SUBP:-} 2>&1 | grep -v -i warn
echo "RIB CTRL $V DONE"
