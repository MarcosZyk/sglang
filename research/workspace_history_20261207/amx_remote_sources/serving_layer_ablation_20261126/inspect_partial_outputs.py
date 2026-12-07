from pathlib import Path
import collections
import json
assert Path("/.dockerenv").exists()
p=Path("/workspace/reports/kda_system/serving_layer_ablation_20261126/a3b_e2e_v2/status.json")
d=json.loads(p.read_text())
groups=collections.defaultdict(dict)
for row in d["rows"]:
    groups[(row["case"],row["rep"])][row["label"]]=row
for key, g in groups.items():
    if len(g)!=3:
        continue
    baseline={q["request"]:q["output_ids"] for q in g["fixed_A"]["requests"]}
    baseline_b={q["request"]:q["output_ids"] for q in g["fixed_B"]["requests"]}
    final={q["request"]:q["output_ids"] for q in g["fixed_optimized"]["requests"]}
    print(key, "baseline A/B equal", all(baseline[n]==baseline_b[n] for n in baseline))
    for n, tokens in baseline.items():
        other=final[n]
        first=next((i for i,(a,b) in enumerate(zip(tokens,other)) if a!=b),None)
        match=sum(a==b for a,b in zip(tokens,other))
        print("  ",n,"first mismatch",first,"matching",match,"/",len(tokens))
