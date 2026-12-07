"""Exact logical staging bytes from the audited V7 Work::size; no timing bound."""
from pathlib import Path
import csv,hashlib,json
assert Path("/.dockerenv").exists()
HERE=Path(__file__).resolve().parent;OUT=Path("/workspace/reports/kda_system/paper_clean_20261207/exp1_inventory");OUT.mkdir(parents=True,exist_ok=True)
source=HERE/"gpu_v7_audit.cpp";s=source.read_text()
for expr in ("grow_buffer(qn,T*H*D)","grow_buffer(snap,NT*H*D*D)","grow_buffer(diag,NT*H*C*SUB)","w.size(s,chunk,false)"):assert expr in s
rows=[]
for T in (1024,2048,4096,8192,16384,32768):
 H,D,C,SUB=32,128,64,16;NT=(T+C-1)//C
 arrays=[("qn",(T,H,D),"bf16",2),("kn",(T,H,D),"bf16",2),
 ("U",(NT,H,C,D),"bf16",2),("Z",(NT,H,C,D),"bf16",2),("Kend",(NT,H,C,D),"bf16",2),("delta",(NT,H,C,D),"bf16",2),
 ("F",(NT,H,C,C),"bf16",2),("inv",(NT,H,C,C),"bf16",2),("diag",(NT,H,C,SUB),"fp32",4),("snap",(NT,H,D,D),"bf16",2)]
 total=0
 for name,shape,dtype,itemsize in arrays:
  from math import prod
  n=prod(shape)*itemsize;total+=n
  rows.append({"T":T,"scope":"core_cross_stage","tensor":name,"shape":str(list(shape)),"dtype":dtype,"bytes":n,"MiB":n/(1<<20)})
 rows.append({"T":T,"scope":"core_cross_stage","tensor":"TOTAL","shape":"","dtype":"","bytes":total,"MiB":total/(1<<20)})
 # core_prefill_prefix borrows the graph's FP32 prefix. A retained Work.prefix
 # from an earlier owned-prefix call is unused and excluded from logical bytes.
 n=T*H*D*4
 rows.append({"T":T,"scope":"borrowed_graph_buffer","tensor":"prefix","shape":str([T,H,D]),"dtype":"fp32","bytes":n,"MiB":n/(1<<20)})
 raw=(3*T*H*D+T*H*D+T*H*D+T*H)*2
 rows.append({"T":T,"scope":"projected_raw_inputs","tensor":"mixed_qkv+raw_gate+raw_norm_gate+raw_beta","shape":"BF16 logical payload; confirm against actual capture dtypes","dtype":"bf16","bytes":raw,"MiB":raw/(1<<20)})
with (OUT/"staging_bytes.csv").open("w",newline="") as f:
 w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
(OUT/"inventory.json").write_text(json.dumps({"complete":True,"rows":rows,"source_sha256":hashlib.sha256(source.read_bytes()).hexdigest(),
 "scope":"Live logical array sizes. Excludes thread-local GEMM packing scratch, source inputs/output, and retained capacity above current T.",
 "prefix":"Borrowed activated prefix in graph workspace; no Work.prefix is accessed. Previously constructed owned-prefix storage may be retained and is excluded. Norm reuses the same graph value buffer."},indent=2)+"\n")
print("V7_INVENTORY",[(r["T"],r["MiB"]) for r in rows if r["tensor"]=="TOTAL"],flush=True)
