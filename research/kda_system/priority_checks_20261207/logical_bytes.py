"""Source-derived logical input bytes; these are not measured DRAM transfers."""
from pathlib import Path
import json
assert Path("/.dockerenv").exists()
HERE=Path(__file__).resolve().parent
rows=[]
for L in (1024,2048,4096,8192,16384,32768):
 H=32;D=128
 operands={"Q_bf16":L*H*D*2,"K_bf16":L*H*D*2,"activated_gate_fp32":L*H*D*4,"beta_fp32":L*H*4}
 for name,copies in (("S1",1),("S2",1),("S3",2),("Shared",1)):
  prep=sum(operands.values())*copies
  consume_v=L*H*D*2
  consume_beta=L*H*4*(2 if name in ("S3","Shared") else 1)
  rows.append({"length":L,"variant":name,"prepare_operand_unique_bytes":operands,
   "prepare_input_logical_bytes":prep,"consume_V_logical_bytes":consume_v,"consume_beta_logical_bytes":consume_beta,
   "output_logical_bytes":L*H*D*2,"redundant_prepare_input_bytes_vs_one_copy":sum(operands.values())*(copies-1)})
result={"complete":True,"scope":"One Layer1 recurrence call, B1 H32 D128 C32. Logical source-level input loads only; excludes internal buffers, state traffic, line overfetch and cache hits.",
 "interpretation":"Q/K are read from BF16 once per prepare call; normalization's second pass rereads FP32 scratch. V is partitioned by value rows and not duplicated. Projected raw norm_gate belongs to common output_norm outside recurrence and is not duplicated preparation input.",
 "W_effect":"Current consume() still packs/decays/updates state once per chunk. W8 groups prepare and consume phases; it can change cache/instruction locality, but does not reduce the source-level number of state accesses by eight.",
 "state_io_scope":"A source-level state-access count is not a DDR-byte measurement. Repeated state accesses can hit L1/L2; do not infer bandwidth saturation from logical byte totals.",
 "rows":rows}
(HERE/"evidence/logical_input_bytes.json").parent.mkdir(parents=True,exist_ok=True)
(HERE/"evidence/logical_input_bytes.json").write_text(json.dumps(result,indent=2)+"\n")
print("LOGICAL_INPUT_BYTES_EXPORTED",len(rows))
