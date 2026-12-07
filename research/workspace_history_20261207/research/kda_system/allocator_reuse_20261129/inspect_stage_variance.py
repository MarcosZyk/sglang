"""Print formal per-request stage clocks around small scaling kinks."""
import json
import statistics as st
from pathlib import Path
ROOT = Path("/workspace")
runs = (
    ROOT / "reports/kda_system/a3b_allocator_pool_20261129/pool_sweep_20261129T111923Z",
    ROOT / "reports/kda_system/a3b_allocator_pool_20261129/pool_sweep_20261129T112501Z",
)
rows = []
for run in runs:
    for path in sorted(run.glob("load_*/layer_trace.jsonl")):
        rows += [json.loads(s) for s in path.read_text().splitlines() if s]
for length in (1024,1536,2048,3072,4096):
    a = [x for x in rows if x["control"]["phase"] == "measurement" and x["control"]["length"] == length]
    print("LENGTH",length,"n",len(a))
    for name, extract in (
        ("norm",lambda x:x["operator_phase_ms"]["gated_norm"]),
        ("outproj",lambda x:x["attention_ns"]["output_projection"]/1e6),
        ("rec",lambda x:x["operator_phase_ms"]["recurrence"]),
        ("moe",lambda x:x["layer_ns"]["moe"]/1e6),
    ):
        v = [round(extract(x),4) for x in a]
        print(name,"median",round(st.median(v),4),"values",v)
