"""Record installed OpenMP partitioning and exact full-inverse work counts."""
from capacity_common import *
import torch
torch.set_num_threads(1)
header=Path(torch.__file__).parent/"include/ATen/ParallelOpenMP.h"
text=header.read_text()
assert "chunk_size = divup((end - begin), num_threads)" in text and "begin_tid = begin + tid * chunk_size" in text
target=O/"CAPACITY_MODEL_AUDIT.json";assert not target.exists()
(O/"ATen_ParallelOpenMP.snapshot.h").write_text(text)
def partition(J,P):
    if J==0:return {"executing_workers":0,"jobs_per_worker_upper":0,"team_threads":P}
    grain=math.ceil(J/P);active=math.ceil(J/grain)
    return {"executing_workers":active,"jobs_per_worker_upper":grain,"team_threads":P,
            "worker_jobs":[max(0,min(grain,J-i*grain)) for i in range(P)]}
design=json.loads((O/"DESIGN_PLAN.json").read_text());results=[]
for case in design["cases"]:
    for v in case["variants"]:
        C=v["parameters"]["chunk"];n=C//16;J=v["counts"]["jobs"]["inter-coefficients + inverse"];P=case["cores"]
        # Each sub-block inverse product is16x16x16 FP32.
        per_chunk=n*(n-1)*(n+4)//6
        table={phase:partition(jobs,P) for phase,jobs in v["counts"]["jobs"].items()}
        results.append({"case":case["name"],"variant":v["id"],"parameters":v["parameters"],"partitions":table,
                        "full_inverse_FP32_dot_calls_per_job":per_chunk,"full_inverse_FP32_dot_calls_total":J*per_chunk,
                        "full_inverse_nominal_FLOPs":J*per_chunk*2*16**3,
                        "full_inverse_critical_worker_dot_calls":per_chunk*table["inter-coefficients + inverse"]["jobs_per_worker_upper"],
                        "inverse_L_M_bytes_per_worker":v["local_capacity"]["inverse_L_M_allocation"],
                        "small_grid":v["counts"]["small_grid"],"snapshot_logical_bytes":v["counts"]["snapshot_logical_bytes"]})
audit={"complete":True,"utc":utc(),"torch_version":torch.__version__,"header_path":str(header),"header_sha256":sha(header),
       "analytical_not_measured_worker_counts":True,
       "rule":"For grain0 and J>0: g=ceil(J/P), executing workers=ceil(J/g). OpenMP creates P threads, but only tid with tid*g<J receives work.",
       "inverse_count":"n=C/16. Full merge contains n(n-1)(n+4)/6 FP32 16x16x16 matrix calls per chunk/head, including the final diagonal-inverse multiplication.",
       "complexity":"Full inverse merge costs O(Nc*H*C^3), approximately O(B*H*T*C^2) at full chunks. Inverse L/M scratch is8*C*(C+padding) bytes per executing worker. Direct response solve avoids constructing this full inverse.",
       "scope":"Models this frozen CPU port and installed ATen/OpenMP implementation. Numeric precision, library overhead, cache/allocator cost, and launch fusion are additional constraints; no global optimum or cache-miss measurement is asserted.",
       "results":results,"hashes":{str(f.relative_to(R)):sha(f) for f in [S/"audit_capacity_model.py",O/"DESIGN_PLAN.json",O/"PILOT_SUMMARY.json"]}}
write(target,audit)
for case,variant in [("M_H32_P80","C432_S64"),("M_H32_P96","C432_S64"),("M_H32_P64","C64_S64"),("M_H32_P64","C656_S64"),("L_H32_P64","C3424_S64")]:
    r=next(x for x in results if x["case"]==case and x["variant"]==variant)
    print(case,variant,"busy",r["partitions"]["inter-coefficients + inverse"]["executing_workers"],"FP32 dots",r["full_inverse_FP32_dot_calls_total"],"scratch MiB",r["inverse_L_M_bytes_per_worker"]/2**20,flush=True)
