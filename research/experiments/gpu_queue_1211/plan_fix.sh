#!/usr/bin/env bash
# after the yardstick driver appends the arms to GPU 4's plan: hf_stm runs on GPU 3 instead -> neutralise its two lines on GPU 4
Q=/workspace/scratch/q1211; F=$Q/plan_g4b.txt
until grep -q "appended" /workspace/scratch/g1/yard_driver.out 2>/dev/null; do sleep 30; done
sleep 5
sed -i 's|^train hf_stm .*|# hf_stm moved to GPU 3 (plan_g3)|; s|^dump hf_stm fvall,fhf$|# hf_stm dump moved to GPU 3|' $F
echo "$(date -u +%H:%M:%S) plan_g4b fixed:"; cat $F | cut -c1-90
