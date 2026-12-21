#!/usr/bin/env python
"""L6 audit: GPU-hours (training + dumps, from gpu_segments.csv) split by what became of them."""
import pandas as pd, os
OUT = os.path.dirname(os.path.abspath(__file__))
s = pd.read_csv(os.path.join(OUT, "gpu_segments.csv"))
cat = {
 # ancestors / members of the final fusion (submission 15) and its bundle specialists
 "a01r_s1024": "final lineage", "c01_r3": "final lineage", "c03_long": "final lineage", "c04_st": "final lineage",
 "c05_st": "final lineage", "c10_long": "final lineage", "c11_st": "final lineage", "c12_long": "final lineage",
 "d10_cst": "final lineage", "d11_cst": "final lineage", "d12_cst": "final lineage", "e22_cst": "final lineage",
 "g31_cst": "final lineage", "r51_rib": "final lineage", "r53_ribc": "final lineage",
 # never in any final file / abandoned
 "e01_cnb": "dead: independent B", "i01_s77": "dead: independent S (never dumped)", "i02_cnb5": "dead: independent B",
 "x01_f0": "dead: cross-fit (never dumped)", "c02_st": "superseded (subs 4)", "e21_cst": "superseded (subs 12-14)",
 "c06_mp": "dead: 4k fine-tune", "c07_sc": "dead: 4k fine-tune", "c08_scbw": "dead: 4k fine-tune", "c09_all": "dead: 3k fine-tune",
 "g01_noaug": "dead: 3k fine-tune", "t31_st": "dead: stopped", "a02r_s1664": "early probes", "b01_r2": "early probes",
 "b02_r2": "early probes", "a01_s1024": "early probes", "a02_s1664": "early probes", "d01_ft_band": "dead: OOM", "overfit_cpu": "early probes",
}
s["cat"] = s.run.map(cat).fillna("other")
g = s.groupby("cat").hours.sum().sort_values(ascending=False)
print(g.round(2).to_string()); print("total %.1f" % g.sum())
fl = g.get("final lineage", 0); print("share in the final lineage %.0f %%" % (100 * fl / g.sum()))
short = s[s.run.isin(["c04_st", "c05_st", "c06_mp", "c07_sc", "c08_scbw", "c09_all", "c11_st", "g01_noaug", "t31_st", "c02_st"])]
print("short fine-tunes (2.4k-8k steps) incl. their dumps: %.1f GPU-h in %d runs" % (short.hours.sum(), short.run.nunique()))
sup = s[s.run.isin(["c10_long", "c12_long"])]; print("supervised cycles c10/c12 incl. dumps: %.1f GPU-h" % sup.hours.sum())
st = s[s.run.isin(["d10_cst"])]; print("d10 (the lever that moved the board +0.27) incl. dumps: %.1f GPU-h" % st.hours.sum())
