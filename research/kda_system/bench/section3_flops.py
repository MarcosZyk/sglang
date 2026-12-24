"""Config-driven arithmetic audit, no performance sampling. Docker only."""
from pathlib import Path
import argparse,hashlib,json
assert Path("/.dockerenv").exists(),"Use Docker"
p=argparse.ArgumentParser();p.add_argument("--config",required=True);p.add_argument("--dest",required=True)
a=p.parse_args();file=Path(a.config);cfg=json.loads(file.read_text())
h=cfg["hidden_size"];H=cfg["linear_attn_config"]["num_heads"];D=cfg["linear_attn_config"]["head_dim"]
C=64;S=16;V=cfg["v_head_dim"];expert=cfg["moe_intermediate_size"];active=cfg["num_experts_per_token"];shared=cfg["num_shared_experts"]
assert D==V==128 and C%S==0
# Full decoder layer1 (zero-based index1), active routed and shared expert matmuls.
projections={"QKV":2*h*H*(2*D+V),"O":2*h*H*V,"beta":2*h*H,
 "forget_and_norm_gate_a":4*h*D,"forget_and_norm_gate_b":4*D*H*D,
 "router":2*h*cfg["num_experts"],"routed_MoE":6*h*expert*active,
 "shared_experts":6*h*expert*shared}
# Canonical V7 non-safe path's dot/solve arithmetic, 2 FLOPs per MAC.
# Diagonal FP32 dots are triangular; inter-block BF16 dots are rectangular.
diag_pairs=(C//S)*S*(S+1)//2
inter_pairs=sum(S*S for i in range(C//S) for j in range(i))
diag_inverse=(C//S)*S*(S-1)*(S+1)//3
merge_inverse=sum(2*S**3*(i-j+1) for i in range(C//S) for j in range(i))
per_chunk={"QK_KK_coeff":4*D*(diag_pairs+inter_pairs),
 "matrix_inverse":diag_inverse+merge_inverse,"recompute_UZ":4*C*C*D,
 "state_prediction":2*C*D*V,"state_update":2*C*D*V,
 "output_state":2*C*D*V,"output_local":2*C*C*V}
# No chunkwise CPU-native savings included; this is G's actual matrix/solve work.
rows=[]
for L in (1024,8192,32768):
 core={k:v*H*(L//C) for k,v in per_chunk.items()}
 layer={k:v*L for k,v in projections.items()};core_total=sum(core.values())
 total=sum(layer.values())+core_total
 rows.append({"length":L,"G_recurrence_matmul_solve_flops":core_total,
  "G_core_components":core,"layer_projection_MoE_flops":layer,
  "full_layer_matmul_solve_flops":total,"KDA_fraction_pct":100*core_total/total,
  "rounded_to_one_decimal_pct":round(100*core_total/total,1),
  "short_conv_flops_separate":2*L*3*H*D*cfg["linear_attn_config"]["short_conv_kernel_size"]})
result={"model":file.parent.name,"config_sha256":hashlib.sha256(file.read_bytes()).hexdigest(),
 "representative_layer_index":1,"layer_is_MoE":1>=cfg["first_k_dense_replace"],
 "formula_per_chunk":per_chunk,"projection_per_token":projections,"rows":rows,
 "convention":"2 FLOPs per MAC; exact V7 dot/FP32 inverse arithmetic; complete layer matmul/solve denominator; elementwise norm/activation/routing, exp, scalar gate and conv excluded from main conventional FLOPs count",
 "claim_2_5_percent":"Rounded conventional arithmetic fraction, not exactly 2.500%; no hardware FLOP-counter claim",
 "length_dependency":"KDA and projection/active-expert work both linear in L for this KDA layer; full-attention layers are not part of this layer denominator"}
Path(a.dest).write_text(json.dumps(result,indent=2)+"\n");print(json.dumps(result,indent=2))
