"""Apply the previously declared performance rule without an A/A veto."""
from pathlib import Path
import argparse,hashlib,json
assert Path("/.dockerenv").exists()
p=argparse.ArgumentParser();p.add_argument("root");a=p.parse_args()
root=Path(a.root);d=json.loads((root/"paired.json").read_text())
assert d["collection_complete"]
rows={r["length"]:r for r in d["rows"] if r["metric"]=="prefill_kernel_ms"}
assert set(rows)=={1024,2048,4096,8192,16384,32768}
long_win=all(r["load_min"]>1 for L,r in rows.items() if L>=4096)
short_ok=all(r["load_min"]>=.98 for L,r in rows.items() if L<=2048)
system_ok=all(r["paired_gm"]>=.98 for r in d["rows"] if r["metric"] in ("layer1_ms","model_forward_ms","e2e_prefill_ms"))
result={"complete":True,"recommendation":"Shared" if long_win and short_ok and system_ok else "S3",
 "scope":"64-core recommendation only; does not modify the frozen kernel or lock an author's paper choice.",
 "rule_origin":"paper_clean_20261207/select_final.py performance criteria; superseded A/A veto removed by 15e5ef17de.",
 "all_three_loads_win_at_ge_4k":long_win,"no_gt_2pct_short_regression":short_ok,"no_gt_2pct_system_regression":system_ok,
 "aa_auto_veto":False,"paired_sha256":hashlib.sha256((root/"paired.json").read_bytes()).hexdigest(),"kernel_rows":list(rows.values())}
target=root/"final_recommendation.json";assert not target.exists()
target.write_text(json.dumps(result,indent=2)+"\n");print("PRIORITY_RECOMMENDATION",result["recommendation"],flush=True)
