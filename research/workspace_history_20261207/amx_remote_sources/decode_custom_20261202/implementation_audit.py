"""Allocation and compiler evidence, separate from performance timing."""
from common import *
import subprocess,re,collections
dest=ROOT/"reports/kda_system/decode_custom_20261202";dest.mkdir(parents=True,exist_ok=True)
audit={"affinity":affinity,"allocation_scope":"PyTorch tensor allocator events, not Python/C10 metadata malloc"}
f=fixture(1)
for name in ("Base","Alg2","FuseRow1","FuseAlg2"):
 run(f,name)
 with torch.profiler.profile(activities=[torch.profiler.ProfilerActivity.CPU],profile_memory=True) as prof:
  for _ in range(32):run(f,name)
 events=[{"op":x.key,"count":x.count,"self_cpu_bytes":x.self_cpu_memory_usage} for x in prof.key_averages()]
 mallocs=[x for x in events if x["op"] in ("aten::empty","aten::empty_strided","aten::zeros","aten::to","aten::_to_copy")]
 assert not mallocs,(name,mallocs)
 audit.setdefault("allocations",{})[name]={"steps":32,"tensor_allocation_ops":mallocs,"events":events}
binary=ROOT/".cache/torch_extensions/kda_decode_custom_20261202/kda_decode_custom_20261202.so"
assembly=subprocess.check_output(["objdump","-d","-C",str(binary)],text=True)
(dest/"decode_disassembly.txt").write_text(assembly)
sections=re.split(r"(?m)^([0-9a-f]+ <[^\n]+>):\n",assembly)
functions=[]
for i in range(1,len(sections),2):
 label=sections[i];body=sections[i+1]
 if "kda_decode_custom" not in label or not ("rows<" in label or "omp_fn" in label or "tile32" in label):continue
 # Stack accesses also include Operands, conv temporaries and FP32 readout,
 # so counts alone do not prove live-state spills.
 functions.append({"symbol":label,"zmm_stack_accesses":len(re.findall(r"[^\n]*(?:%zmm[^\n]*\(%r(?:sp|bp)\)|\(%r(?:sp|bp)\)[^\n]*%zmm)",body)),
  "lines":len(body.splitlines())})
audit["assembly_functions"]=functions
audit["source_sha256"]=sha(HERE/"decode.cpp")
(dest/"implementation_audit.json").write_text(json.dumps(audit,indent=2)+"\n")
print("IMPLEMENTATION_AUDIT",audit["allocations"],flush=True)
