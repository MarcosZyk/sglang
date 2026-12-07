"""Lock the uniform 64-core final design from direct S3/Shared serving pairs."""
from pathlib import Path
import argparse,hashlib,json
assert Path("/.dockerenv").exists()
p=argparse.ArgumentParser();p.add_argument("root");a=p.parse_args()
root=Path(a.root);HERE=Path(__file__).resolve().parent
data=json.loads((root/"paired.json").read_text())
assert data["complete_loads"]==3
rows={int(r["case"].split("_")[0].removeprefix("prefill")):r for r in data["rows"] if r["metric"]=="prefill_kernel_ms"}
assert set(rows)=={1024,2048,4096,8192,16384,32768}
assert all(r["strict_gate"] or r["short_exception"] for r in rows.values()),("noisy adjudication",rows)
assert all(r["strict_gate"] for r in data["rows"] if r["metric"] in ("layer1_ms","model_forward_ms","ttft_ms"))
# Predeclared stability rule: all 3 loads favor Shared at >=4K; <=2K has
# no load more than 2% slower. Layer/model/TTFT point estimates may not regress >2%.
long_win=all(min(r["load_ratios"])>1 for L,r in rows.items() if L>=4096)
short_ok=all(min(r["load_ratios"])>=.98 for L,r in rows.items() if L<=2048)
system_ok=all(r["paired_gm"]>=.98 for r in data["rows"] if r["metric"] in ("layer1_ms","model_forward_ms","ttft_ms"))
final="Shared" if long_win and short_ok and system_ok else "S3"
result={"complete":True,"final":final,"source":str(root),"paired_sha256":hashlib.sha256((root/"paired.json").read_bytes()).hexdigest(),
        "rule":{"all_three_loads_win_at_ge_4k":long_win,"no_gt_2pct_short_regression":short_ok,"no_gt_2pct_system_regression":system_ok},
        "kernel_rows":list(rows.values()),"private_fallback_requires_naive_shared_diagnostic":final=="S3"}
target=HERE/"final_selection.json";assert not target.exists(),"Final is already locked; do not silently overwrite."
target.write_text(json.dumps(result,indent=2)+"\n");print("FINAL_DESIGN_LOCKED",final,flush=True)
