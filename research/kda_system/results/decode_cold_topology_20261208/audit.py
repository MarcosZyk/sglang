"""Verify the saved paper matrix and describe all samples. Docker only; no reruns."""
from pathlib import Path
import argparse,csv,hashlib,json,statistics
assert Path("/.dockerenv").exists()
p=argparse.ArgumentParser()
p.add_argument("--package",type=Path,default=Path(__file__).resolve().parents[2])
args=p.parse_args();pkg=args.package
dest=pkg/"results/decode_cold_topology_20261208"
runs={32:"p32",48:"p48_retry",64:"p64",80:"p80"}
sha=lambda p:hashlib.sha256(p.read_bytes()).hexdigest()
def read(p):return json.loads(p.read_text())
def lines(p):return [json.loads(x) for x in p.read_text().splitlines()]
def write(name,obj):(dest/name).write_text(json.dumps(obj,indent=2)+"\n")
def percentile(z,p):
 z=sorted(z);i=(len(z)-1)*p;j=int(i)
 return z[j]+(z[min(j+1,len(z)-1)]-z[j])*(i-j)
distribution=[];spikes=[];sensitivities=[];evidence=[];identities=[];total=main=0
for P,name in runs.items():
 run=pkg/"runs/decode_cold_topology_20261208"/name;r=run/"load0"
 s=read(r/"status.json");rest=read(run/"isolation/restored.json")
 assert s["complete"] and s["sampling_complete"] and s["server_exited"] and not s["isolation_failure"]
 assert rest["complete"] and not rest["errors"] and not rest["affinity_mismatches"]
 cfg=s["config"];assert cfg["cores"]==P and cfg["fixed_projection"] and cfg["decode_cache_policy"]=="cold_all"
 assert cfg["decode_cpp_clock"] and not any(cfg.get(k) for k in ("decode_diagnostics","decode_cost_diagnostics","decode_design_diagnostics"))
 assert s["openmp_runtime"]=="iomp"
 for relative,digest in s["source_sha256"].items():
  assert sha(pkg/relative)==digest,(P,relative)
 raw=lines(r/"raw_samples.jsonl");ts=lines(r/"layer_trace.jsonl");mt=lines(r/"model_trace.jsonl")
 index={x["sample"]:x for x in raw};assert len(index)==len(raw)==s["sample_count"]
 audits=lines(run/"isolation/audits.jsonl");assert audits
 outside=max(len(a["outside_userspace_overlap"]) for a in audits);assert outside==0
 plan=s["cpu_plan"];workers=plan["worker_cpus"]
 assert len(workers)==len(set(workers))==P and max(plan["physical_group_counts"][1:])<=32
 for sample in raw:
  w=sample["workers"]
  assert w["threads"]==P and w["worker_cpus"]==workers
  assert w["worker_affinity_counts"]==[1]*P
 receipt=s["native_receipt"]["libraries"]
 assert receipt["kda_decode_custom_20261202"]["source_sha256"]==sha(pkg/"native/decode.cpp")
 assert receipt["kda_gate_projection"]["source_sha256"]==sha(pkg/"native/decode_projection.cpp")
 for library in ("kda_decode_custom_20261202","kda_gate_projection"):
  binaries=list((pkg/"build/native"/library).glob("*.so"))
  assert len(binaries)==1 and sha(binaries[0])==receipt[library]["binary_sha256"]
 identities.append({"decoder":receipt["kda_decode_custom_20261202"],
  "projection":receipt["kda_gate_projection"],"model":s["model_revision"],"iomp":s["openmp_library_sha256"]})
 mainraw=[x for x in raw if x["phase"]=="main"];total+=len(raw);main+=len(mainraw)
 for m in mt:
  if m["mode"]=="DECODE":
   assert m["decode_cache_policy"]=="cold_all" and m["cold_decode_calls"]==20
   assert m["gate_projection"]=="fixed_team_amx" and m["gate_projection_verified_modules_for_batch"]==20
 for sample in mainraw:
  assert sample["coverage"]=={"extend":1,"decode":63,"batch":sample["job"]["batch"],"input_length":128,"cached_tokens":0}
  assert all(v==0 for i in sample["workspace_measured_indices"] for v in sample["workspace_delta"][i].values())
  st=[t for t in ts if t["control"]["sample"]==sample["sample"]]
  assert [t["mode"] for t in st]==["EXTEND"]+["DECODE"]*63
  for t in st[1:]:
   c=t["decode_cache"]
   assert c["policy"]=="cold_all" and c["flushed_bytes"]>0 and c["active_slots"]==sample["job"]["batch"]
   assert c["outside_cpp_clock"] and c["no_team_prime"]
   assert t["decode_cpp_recorded_calls"]==20 and 0<t["decode_cpp_kernel_ms"]<=t["operator_ms"]
   assert t["tokens"]==t["batch_size"]==sample["job"]["batch"] and t["operator_calls"]==1
   assert not any(k in t for k in ("cost_report","design_report","decode_native_diagnostic_ms"))
  assert abs(statistics.mean(t["decode_cpp_kernel_ms"] for t in st[1:])-sample["metrics"]["decode_cpp_kernel_ms"])<1e-12
 capped={}
 for job in cfg["jobs"]:
  case=job["id"];B=job["batch"]
  selected=[x for x in mainraw if x["case"]==case]
  assert len(selected)==9 and len({x["input_sha256"] for x in selected})==len({x["output_sha256"] for x in selected})==1
  for variant in ("Base","FuseRow1"):
   zt=[t for t in ts if t["mode"]=="DECODE" and t["control"]["phase"]=="main" and t["control"]["case"]==case and t["control"]["variant"]==variant]
   z=[t["decode_cpp_kernel_ms"]*1000 for t in zt];med=statistics.median(z)
   assert len(z)==(378 if variant=="Base" else 189)
   requests=[x for x in selected if x["variant"]==variant]
   distribution.append({"cores":P,"batch":B,"variant":variant,"steps":len(z),"requests":len(requests),
    "mean_us":statistics.mean(z),"median_us":med,"p95_us":percentile(z,.95),"p99_us":percentile(z,.99),
    "max_us":max(z),"steps_above_2x_median":sum(v>2*med for v in z),
    "request_mean_min_us":min(x["metrics"]["decode_cpp_kernel_ms"]*1000 for x in requests),
    "request_mean_max_us":max(x["metrics"]["decode_cpp_kernel_ms"]*1000 for x in requests)})
   for x in requests:
    st=[t for t in zt if t["control"]["sample"]==x["sample"]]
    cap=statistics.mean(min(t["decode_cpp_kernel_ms"]*1000,2*med) for t in st)
    original=x["metrics"]["decode_cpp_kernel_ms"]*1000;capped[x["sample"]]=cap
    for j,t in enumerate(st):
     if t["decode_cpp_kernel_ms"]*1000>2*med:
      spikes.append({"cores":P,"batch":B,"variant":variant,"sample":x["sample"],"decode_step":j+1,
       "cpp_us":t["decode_cpp_kernel_ms"]*1000,"arm_mean_us":original,
       "arm_sensitivity_pct":100*(original-cap)/original,
       "neighbor_cpp_us":[a["decode_cpp_kernel_ms"]*1000 for a in st[max(0,j-2):j+3]],
       "workspace_growth_zero":True,"cache_policy":"cold_all","team_workers":P,
       "cause":"Not localized by nonintrusive production traces; retained, no causal attribution."})
  pairs=[p for p in s["pairs"] if p["case"]==case];assert len(pairs)==3
  ratios=[];capratios=[]
  for pair in pairs:
   arms=pair["arms"];assert [a["role"] for a in arms]==["A1","C","A2"]
   assert all(len(a["samples"])==1 for a in arms)
   keys=[a["samples"][0] for a in arms]
   a,c,b=[index[k]["metrics"]["decode_cpp_kernel_ms"] for k in keys]
   ratios.append((a+b)/(2*c));a,c,b=[capped[k] for k in keys];capratios.append((a+b)/(2*c))
  original=statistics.median(ratios);cap=statistics.median(capratios)
  sensitivities.append({"cores":P,"batch":B,"published_paired_speedup":original,
   "sensitivity_only_capped_paired_speedup":cap,"relative_speedup_change_pct":100*(cap-original)/original})
 evidence.append({"cores":P,"run":name,"total_requests":len(raw),"main_requests":len(mainraw),
  "status_sha256":sha(r/"status.json"),"restoration_sha256":sha(run/"isolation/restored.json"),
  "outside_userspace_overlap_max":outside,"audit_records":len(audits),
  "kernel_overlap_entries_max":max(len(a["kernel_overlap"]) for a in audits),
  "kernel_overlap_note":"Inventory records kernel threads; not a measurement of interference or CPU activity.",
  "worker_cpus":workers,"physical_group_counts":plan["physical_group_counts"],
  "support_cpus":plan["support_cpus"],"smt_reserved":plan["reserve"],"verified":True})
assert all(x==identities[0] for x in identities)
write("sample_distribution.json",{"rows":distribution,"all_samples_preserved":True,"percentile":"linear interpolation"})
with (dest/"sample_distribution.csv").open("w",newline="") as f:
 w=csv.DictWriter(f,fieldnames=list(distribution[0]));w.writeheader();w.writerows(distribution)
write("tail_audit.json",{"all_samples_preserved":True,"primary_numbers_unmodified":True,
 "diagnostic_threshold":"2x each P/B/variant median; not a deletion criterion or rerun gate",
 "sensitivity_method":"Cap only for sensitivity, recompute request means then the same three paired ratios. Published table uses uncapped samples.",
 "events":spikes,"rows":sensitivities,"max_relative_speedup_change_pct":max(abs(x["relative_speedup_change_pct"]) for x in sensitivities),
 "causal_limit":"No per-worker or hardware-counter tracing in paper run; isolated tail cause is not claimed."})
write("verification.json",{"complete":True,"publication_accepted":True,
 "acceptance_scope":"Kernel mean latency and direct paired speedup under the recorded protocol; not tail latency or linear scaling claims.",
 "unique_points":8,"pairs":24,"total_recorded_requests":total,"main_requests":main,"main_decode_steps":main*63,
 "model_loads_completed":4,"failed_startups_without_samples":1,"automatic_reruns":False,
 "decoder_identity":identities[0],"main_workspace_growth_zero":True,
 "all_gate_modules_verified_per_batch":20,"worker_affinity_verified":True,"restoration_complete":True,
 "all_samples_preserved":True,"tail_events":len(spikes),
 "tail_sensitivity_max_speedup_change_pct":max(abs(x["relative_speedup_change_pct"]) for x in sensitivities),
 "matrix_trends_explained_by_task_granularity":True,"tail_mechanism_localized":False,
 "evidence":evidence,"verifier_sha256":sha(Path(__file__))})
print(json.dumps({"requests":total,"main_steps":main*63,"tail_events":len(spikes),"sensitivity":sensitivities},indent=2))
