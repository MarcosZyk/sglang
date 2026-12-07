"""Logical multiply/add FLOPs of the selected 8K MoE KDA layer, from source shapes."""
from pathlib import Path
import argparse,hashlib,json,math
p=argparse.ArgumentParser();p.add_argument("--capture");a=p.parse_args()
assert Path("/.dockerenv").exists()
ROOT=Path("/workspace");HERE=Path(__file__).resolve().parent
config=ROOT/"models/Kimi-Linear-48B-A3B-Instruct/config.json"
c=json.loads(config.read_text());T=8192;H=c["linear_attn_config"]["num_heads"];D=c["linear_attn_config"]["head_dim"]
hidden=c["hidden_size"];rank=D;C=64;SUB=16;nchunks=T//C;blocks=C//SUB
assert H==32 and D==128 and c["num_experts_per_token"]==8 and c["num_shared_experts"]==1
source=HERE/"gpu_v7_audit.cpp";s=source.read_text()
assert "for(int a0=j0;a0<i0;a0+=SUB)" in s and "Dense::fp(SUB,SUB,SUB" in s
# FLOP convention: 2 per FMA, dot reductions use 2 per product including accumulation.
# Transcendentals, casts, packing, elementwise/norm/routing work are reported separately/omitted.
safe=False;capture_sha=None
if a.capture:
 import torch
 capture=torch.load(a.capture,weights_only=False)["args"]
 assert capture[0].size(0)==T and not capture[17]
 safe=not math.isnan(float(capture[15]));capture_sha=hashlib.sha256(Path(a.capture).read_bytes()).hexdigest()
rows={}
rows["input_qkv_beta_fg_lowrank"]=2*T*hidden*(3*H*D+H+2*rank)
rows["fg_expand"]=2*2*T*rank*(H*D)
rows["output_proj"]=2*T*(H*D)*hidden
rows["moe_routed_shared"]=2*T*hidden*c["moe_intermediate_size"]*3*(c["num_experts_per_token"]+c["num_shared_experts"])
rows["moe_router"]=2*T*hidden*c["num_experts"]
core={}
# Non-safe diagonal: two full 128-feature reductions for each within-16 triangular position.
core["diag_qk_kk_dots"]=nchunks*H*(blocks*SUB*SUB if safe else blocks*SUB*(SUB+1)//2)*(4*D)
core["inter_qk_kk_gemm"]=nchunks*H*(blocks*(blocks-1)//2)*(4*SUB*SUB*D)
diag_inverse=blocks*2*sum(sum(i-j for j in range(i)) for i in range(SUB))
merged=2*SUB**3*sum((i-j)+1 for i in range(1,blocks) for j in range(i))
core["full_inverse"]=nchunks*H*(diag_inverse+merged)
core["U_Z_gemm"]=nchunks*H*(4*C*C*D)
core["state_prediction_gemm"]=nchunks*H*(2*C*D*D)
core["state_update_gemm"]=nchunks*H*(2*D*D*C)
core["incoming_readout_gemm"]=nchunks*H*(2*C*D*D)
core["delta_readout_gemm"]=nchunks*H*(2*C*C*D)
core_total=sum(core.values());total=sum(rows.values())+core_total
out={"complete":bool(a.capture),"safe_gate":safe,"capture_sha256":capture_sha,"T":T,"B":1,"selected_layer_zero_based":1,"model_config_sha256":hashlib.sha256(config.read_bytes()).hexdigest(),
 "core_source_sha256":hashlib.sha256(source.read_bytes()).hexdigest(),"layer_components_flops":rows,"core_components_flops":core,
 "core_flops":core_total,"layer_flops":total,"core_fraction_pct":100*core_total/total,
 "convention":"Logical dot/GEMM/inverse multiply/add FLOPs, FMA=2. Excludes elementwise normalization, gate exp/softplus, casts, routing top-k and packing; excludes padding FLOPs. Not a latency bound."}
dest=ROOT/"reports/kda_system/paper_clean_20261207/exp1_inventory";dest.mkdir(parents=True,exist_ok=True)
(dest/"flops.json").write_text(json.dumps(out,indent=2)+"\n")
print("LOGICAL_CORE_FLOPS_FRACTION_PCT",out["core_fraction_pct"],flush=True)
