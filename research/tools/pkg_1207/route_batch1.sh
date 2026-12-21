cd /workspace/rogii/work; K=/workspace/scratch/pkg
for p in s13s_c04 s12m_c10_c11; do PN=$p bash $K/route_member.sh & done; wait
for p in s13s_c10 s13s_c11; do PN=$p bash $K/route_member.sh & done; wait
for p in s13s_c05 s13s_d10; do PN=$p bash $K/route_member.sh & done; wait
echo "ROUTE BATCH1 DONE"
