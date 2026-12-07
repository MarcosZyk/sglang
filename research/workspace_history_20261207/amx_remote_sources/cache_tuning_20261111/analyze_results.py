"""Aggregate accepted cohorts; preserve and identify every rejected raw cell."""
from common import *
import csv
assert Path("/.dockerenv").exists()
evidence={}
def read(p):
 x=json.loads(p.read_text());evidence[str(p.relative_to(R))]=sha(p);return x
def stage_records(stage,verify_hashes=True):
 p=O/stage;plan=read(p/"plan.json");assert read(p/"ENVIRONMENT_RESTORED.json")["complete"]
 if verify_hashes:
  for name,h in plan["hashes"].items():assert sha(R/name)==h,name
 records=[]
 for config in plan["configs"]:
  record=read(p/f'worker_c{config["cores"]}_r{config["rep"]}.json');assert record["complete"]
  assert record["plan_sha256"]==sha(p/"plan.json")
  records.append((config,record))
 return plan,records
selected=read(O/"SELECTED_DESIGN.json")
assert selected["chunk"]==32 and selected["variant"]==13
assert sha(R/selected["source"])==selected["source_binary_sha256"]
original_source=R/"research/kda_system/kda_flow.cpp";original_binary=R/".cache/torch_extensions/kda_flow/kda_flow.so"
assert sha(original_source)=="c1a0aab3626bef61b04499cb774539de85c3495d06d13d043158bb3e5c986560"
assert sha(original_binary)=="ba56825866c04afeba14ac641ead415640443a10934a26f33d2d48c611b3a597"
base_plan,base_records=stage_records("paired")
new_plan,new_records=stage_records("paired_confirm")
repeated={(int(c),case["name"]) for c,cases in new_plan["selected_by_core"].items() for case in cases}
raw_controls=[];accepted={};accepted_profiles=[];raw_timed_calls=0
for stage,records in [("paired",base_records),("paired_confirm",new_records)]:
 for config,record in records:
  c,rep=config["cores"],config["rep"]
  for row in record["rows"]:
   current_gate=row["AA_control"];gpu_gate=row.get("GPU_AA_control")
   key=(c,row["case"]["name"])
   accept_cohort=(stage=="paired_confirm" or key not in repeated)
   raw_controls.append(dict(stage=stage,cores=c,rep=rep,case=key[1],current=current_gate,GPU=gpu_gate,used_cohort=accept_cohort))
   raw_timed_calls+=sum(len(win["all_ms"]) for arm in row["variants"].values() for win in arm["windows"])
   if not accept_cohort:continue
   assert current_gate["pass_gate"] and (gpu_gate is None or gpu_gate["pass_gate"]),(stage,c,rep,key)
   values={name:arm["median_ms"] for name,arm in row["variants"].items()}
   v=dict(current_C64=statistics.median([values["current_A"],values["current_B"]]),
          tuned_C64=values["tuned_same_C64"],selected_C32=values["tuned"])
   for src,dest in [("cache_v0_C64","cache_control_C64"),("control_at_selected_chunk","cache_control_C32")]:
    if src in values:v[dest]=values[src]
   if "GPU_port_A" in values:v["GPU_port"]=statistics.median([values["GPU_port_A"],values["GPU_port_B"]])
   item=dict(rep=rep,cohort=stage,values=v,validation=row["validation"],
             current_AA_deviation=current_gate["max_relative_deviation"],GPU_AA_deviation=gpu_gate["max_relative_deviation"] if gpu_gate else None)
   accepted.setdefault(key,dict(case=row["case"],cores=c,processes=[]))["processes"].append(item)
   if row.get("profiles"):accepted_profiles.append(dict(case=row["case"],cores=c,rep=rep,cohort=stage,profiles=row["profiles"]))
ratio_pairs=dict(incremental=("current_C64","selected_C32"),same_chunk_incremental=("current_C64","tuned_C64"),
                 selected_chunk_tuning=("cache_control_C32","selected_C32"),same_chunk_tuning=("cache_control_C64","tuned_C64"),
                 GPU_to_selected=("GPU_port","selected_C32"),GPU_to_tuned_C64=("GPU_port","tuned_C64"),
                 chunk_choice=("tuned_C64","selected_C32"))
summaries=[]
for (cores,name),cell in sorted(accepted.items()):
 processes=cell["processes"];assert len(processes)==3 and sorted(x["rep"] for x in processes)==[0,1,2]
 medians={arm:statistics.median(x["values"][arm] for x in processes) for arm in processes[0]["values"]}
 ratios={}
 for key,(num,den) in ratio_pairs.items():
  if num not in medians:continue
  vals=[x["values"][num]/x["values"][den] for x in processes]
  ratios[key]=dict(median=statistics.median(vals),min=min(vals),max=max(vals),per_process=vals)
 summaries.append(dict(cores=cores,case=cell["case"],latency_ms=medians,ratios=ratios,processes=processes))
primary=[next(x for x in summaries if x["cores"]==64 and x["case"]["name"]==name) for name in
         ["S_B1","M_B1","L_B1","M_B4_equal","M_B4_ragged"]]
gm=lambda values:math.exp(statistics.mean(math.log(x) for x in values))
primary_gm={key:gm(x["ratios"][key]["median"] for x in primary) for key in ratio_pairs if all(key in x["ratios"] for x in primary)}
profile_summary=[]
def summarize_profile(profile):
 samples=profile["samples"];names=profile["phase_names"]
 return dict(phase_ms={name:statistics.median(x["critical_phase_ms"][i] for x in samples) for i,name in enumerate(names)},
   wall_ms=statistics.median(x["wall_ms"] for x in samples),
   outside_parallel_ms=statistics.median(x.get("outside_parallel_wall_ms",float("nan")) for x in samples),
   critical_thread_cpu_ms=statistics.median(x["critical_worker"][6]*1000 for x in samples),
   critical_off_cpu_ms=statistics.median(x["critical_off_cpu_ms"] for x in samples),
   critical_chunk_count=statistics.median(x["critical_worker"][9] for x in samples))
for row in accepted_profiles:
 for profile in row["profiles"]:
  profile_summary.append(dict(case=row["case"]["name"],cohort=row["cohort"],cores=row["cores"],rep=row["rep"],arm=profile["arm"],**summarize_profile(profile)))
phase_plan,phase_records=stage_records("layout_phase")
stride_cells={}
for config,record in phase_records:
 for row in record["rows"]:
  assert all(x["pass_gate"] for x in row["AA_controls"].values())
  vals={ld:statistics.median([row["variants"][f"ld{ld}_A"]["median_ms"],row["variants"][f"ld{ld}_B"]["median_ms"]])/phase_plan["iterations_per_phase_call"] for ld in [128,144]}
  stride_cells.setdefault((row["chunk"],row["value_panel"]),[]).append(dict(rep=config["rep"],phase_ms=vals,ratio=vals[128]/vals[144],AA_controls=row["AA_controls"],pointers=row["pointers"]))
stride_summary=[]
for (C,panel),data in sorted(stride_cells.items()):
 assert len(data)==3
 rs=[x["ratio"] for x in data]
 stride_summary.append(dict(chunk=C,value_panel=panel,dense_phase_ms=statistics.median(x["phase_ms"][128] for x in data),
   padded_phase_ms=statistics.median(x["phase_ms"][144] for x in data),padding_ratio=statistics.median(rs),ratio_min=min(rs),ratio_max=max(rs),processes=data))
screen=read(O/"screen/worker_c64_r0.json")
screen_summaries=[]
for row in screen["rows"]:
 v={name:x["median_ms"] for name,x in row["variants"].items()}
 profiles=[]
 for p in row.get("profiles",[]):
  profiles.append(dict(variant=p["variant"],chunk=p["chunk"],**summarize_profile(p)))
 screen_summaries.append(dict(case=row["case"],AA_control=row["AA_control"],latency_ms=v,profiles=profiles))
v2=read(O/"screen_v2/worker_c64_r0.json")
output_summary=[]
for row in v2["rows"]:
 variants={}
 for name in ["current_A","current_B","current_output1_A","current_output1_B","current_output2_A","current_output2_B"]:
  x=row["variants"][name]
  faults=[win["minor_faults"]/len(win["all_ms"]) for win in x["windows"]]
  variants[name]=dict(median_ms=x["median_ms"],minor_faults_per_call=statistics.median(faults))
 profiles=[dict(arm=p["arm"],**summarize_profile(p)) for p in row["profiles"] if p["arm"]["module"]=="kda_cache_profile" and p["arm"]["variant"]==0]
 output_summary.append(dict(case=row["case"],variants=variants,profiles=profiles,
  scope="Exploratory output allocation-policy diagnosis. Default0=zeros;1=empty;2=empty+page pre-touch. Same zero-initialized output in all primary comparisons; these gains are not architectural performance claims."))
padding_plan,padding_records=stage_records("padding_confirm")
padding=[]
for config,record in padding_records:
 for row in record["rows"]:
  assert row["AA_control"]["pass_gate"]
  v=row["variants"];a=statistics.median([v["current_A"]["median_ms"],v["current_B"]["median_ms"]]);b=v["padded"]["median_ms"]
  padding.append(dict(case=row["case"]["name"],rep=config["rep"],unpadded_ms=a,padded_ms=b,ratio=a/b,profiles=[dict(arm=p["arm"],**summarize_profile(p)) for p in row.get("profiles",[])]))
validation=[]
for file in ["VALIDATION.json","VALIDATION_V2.json","VALIDATION_V3.json"]:
 x=read(O/file);assert x["complete"]
 validation.append(dict(file=file,arm_checks=x["arm_checks"],all_same_chunk_bitwise=x.get("all_same_chunk_bitwise",None)))
layout_validation=read(O/"VALIDATION_LAYOUT_PROBE.json");assert layout_validation["complete"]
runtime_validation=read(O/"SELECTED_RUNTIME_VALIDATION.json");assert runtime_validation["complete"]
for name,h in runtime_validation["hashes"].items():assert sha(R/name)==h,name
max_nrms=max(v[side]["normalized_rms"] for x in summaries for proc in x["processes"] for v in proc["validation"].values() for side in ["output","state"])
record=dict(complete=True,utc=datetime.datetime.now(datetime.timezone.utc).isoformat(),selected_design=selected,
 source_original_preserved=True,binary_original_preserved=True,primary=primary,primary_geometric_means=primary_gm,
 all_cells=summaries,raw_control_status=raw_controls,accepted_profile_summary=profile_summary,
 phase_stride_summary=stride_summary,exploratory_screen=screen_summaries,output_page_diagnosis=output_summary,
 full_operator_padding_confirmation=padding,numerical=dict(same_chunk_arm_checks=sum(x["arm_checks"] for x in validation),
  validation_summaries=validation,same_pointer_checks=layout_validation["same_pointer_checks"],
  independent_FP64_phase_checks=layout_validation["independent_FP64_checks"],
  selected_SGLang_frontend_checks=runtime_validation["check_count"],maximum_benchmark_normalized_rms=max_nrms),
 counts=dict(unique_geometry_core_cells=len(summaries),accepted_repeated_cells=sum(len(x["processes"]) for x in summaries),
  operator_processes=len(base_records)+len(new_records),all_raw_operator_timed_calls=raw_timed_calls,
  phase_unique_cells=len(stride_summary),phase_processes=len(phase_records)),
 aggregation="Median window latency per implementation/process; A/A replicas pooled by their median; reported raw latency is median of three process values. Each ratio is median of the three SAME-process ratios. Geometric means average five prescribed primary geometry ratios. One rejected geometry uses its complete three-process repeated cohort; original raw cells are preserved.",
 scope="Complete numerical KDA fresh-state prefill, ServeGen-derived trained A3B H32/D128 geometry replay. CPU reference faithfully ports pinned SGLang GPU dataflow. Separate phase results do not imply full-operator, GPU-device, full-model, serving-SLO or PMU performance.",
 evidence_hashes=evidence)
write(O/"AGGREGATE.json",record)
def csvwrite(path,fieldnames,rows):
 with path.open("w",newline="") as f:
  w=csv.DictWriter(f,fieldnames=fieldnames);w.writeheader();w.writerows(rows)
csvrows=[]
for x in summaries:
 row=dict(case=x["case"]["name"],cores=x["cores"],lengths="+".join(map(str,x["case"]["lengths"])))
 row.update(x["latency_ms"])
 for name,r in x["ratios"].items():row[name]=r["median"];row[name+"_min"]=r["min"];row[name+"_max"]=r["max"]
 csvrows.append(row)
fields=list(dict.fromkeys(k for row in csvrows for k in row));csvwrite(O/"complete_operator.csv",fields,csvrows)
phasecsv=[{k:v for k,v in x.items() if k!="processes"} for x in stride_summary];csvwrite(O/"stride_phase.csv",list(phasecsv[0]),phasecsv)
names=["S_B1","M_B1","L_B1","M_B4_equal","M_B4_ragged"]
lines=["# AMX KDA cache tuning: verified results",
       "",f"Final selected implementation: C32, eight-register value row, coefficient-vector reuse, direct incoming BF16 production. Default padding and compiler barriers remain disabled.",
       "",f"At64 balanced cores the primary GPU-dataflow CPU port comparison is **{primary_gm['GPU_to_selected']:.3f}x geometric mean**. Relative to the preserved AMX C64 implementation, this round adds **{primary_gm['incremental']:.3f}x**; the latter is a diagnostic incremental comparison.",
       "", "Ratios are the median of three same-process ratios; raw latency is the median of three process medians. Their quotients can differ. Every selected control passed the5% gate. No historical ratios are multiplied.",
       "", "| ServeGen geometry | GPU-dataflow CPU port ms | Existing AMX C64 ms | Tuned C64 ms | Selected C32 ms | GPU port / selected | Existing / selected |",
       "|---|---:|---:|---:|---:|---:|---:|"]
for x in primary:
 v=x["latency_ms"];r=x["ratios"]
 lines.append(f"| {x['case']['name']} {x['case']['lengths']} | {v['GPU_port']:.3f} | {v['current_C64']:.3f} | {v['tuned_C64']:.3f} | {v['selected_C32']:.3f} | {r['GPU_to_selected']['median']:.3f}x | {r['incremental']['median']:.3f}x |")
lines+=["", "The fixed-C64 tuned arm reaches "+f"{primary_gm['GPU_to_tuned_C64']:.3f}x geometric mean versus the same reference. At C32 the source-copy control isolates added cache/SIMD tuning from chunk selection.",
        "", "## What changed and why", "",
        "1. Keep the current triangular-solve value row in eight ZMM registers throughout its ordered feedback loop, then store once. At C64 this removes1.97 MiB of source-level local current-row load/store traffic per head/chunk.",
        "2. Reuse query/key vectors while producing causal coefficients; mathematical reduction order is preserved.",
        "3. Emit incoming weighted key/query BF16 rows directly. Removing FP32 r[2*C,128] saves64 KiB scratch and128 KiB logical write/read traffic at C64 (half at C32). FP32 normalization and coefficients remain.",
        "4. Fix one global C32 configuration. The per-token model a/C+b+c*C balances repeated state preparation against token-pair work. Hold-out geometries and32/48/64/80/96-core budgets verify the fixed choice.",
        "", "## L1/L2 conclusions", "",
        "Measured L1D is48 KiB,64 sets,12 ways,64-byte lines; L2 is2 MiB/core. Full owner state/workspace is an L2-level concern; the currently reused correction panel and other streams determine L1 behavior.",
        "A128-float Delta row steps8 lines, so a fixed fragment visits8 of64 L1 sets. At C128 the16 resident lines per visited set exceed12 ways. Padding to144 floats steps9 lines and distributes row starts over all64 sets.",
        "The following SAME-BACKING-POINTER phase experiment keeps all inputs and the per-head scratch base address fixed. All layouts/panels are bitwise equal. Allocation and coefficient preparation are outside timing; times are triangular solve only, amortized over64 repetitions per call.",
        "", "| Chunk | Value panel | Dense solve ms | Padded solve ms | Dense/padded median | Process ratio range |",
        "|---:|---:|---:|---:|---:|---:|"]
for x in stride_summary:lines.append(f"| {x['chunk']} | {x['value_panel']} | {x['dense_phase_ms']:.6f} | {x['padded_phase_ms']:.6f} | {x['padding_ratio']:.3f}x | {x['ratio_min']:.3f}–{x['ratio_max']:.3f}x |")
lines+=["", "Padding helps the C128/R64 regime but has no consistent selected-C32 gain. Smaller panels expose only2/4 independent vector FMA chains versus8 at R128 and usually lose throughput. Capacity, set mapping, and independent accumulation must be considered together. The C128 phase intervention supports a layout-sensitive cause; PMU cache-miss events were denied and no cache-miss count is claimed.",
        "", "## Shared runtime behavior", "",
        "Output initialization remains identical in all primary arms. The separate long-input diagnostic found empty output allocation far slower than zero-init/page pre-touch, accompanied by many more minor faults and high worker CPU time. Several head owners write different fragments of a shared token-major4 KiB page. This behavior prevents treating omitted zero-init as a valid kernel optimization. It is shared execution support.",
        "", "## Validation and reproducibility", "",
        f"- {record['numerical']['same_chunk_arm_checks']} same-chunk numerical arm checks,72 same-pointer layout checks,6 independent FP64 phase checks, and{runtime_validation['check_count']} integration/API checks, including actual SGLang extend/decode calls, passed.",
        f"- {len(summaries)} distinct operator geometry/core cells, three accepted fresh-process observations each. Raw campaigns retain the rejected GPU control and its complete repeated cohort.",
        "- Current source/binary are unchanged. The new selected wrapper and explicit new-process SGLang installer reside beside the tuning sources; existing serving containers were not patched.",
        "- All timing campaigns used the shared pipeline lock, balanced physical-domain binding, cleared LD_PRELOAD, and verified standby-container restoration. Host CPU/kernel settings were not changed.",
        "- Workload lengths/batch geometry come from ServeGen; numerical operands are trained A3B layer0 captures, repeated modulo4096 when necessary. These are operator results.",
        "", "Artifacts: AGGREGATE.json, complete_operator.csv, stride_phase.csv; raw paired/, paired_confirm/, layout_phase/, screen*/ and padding_confirm/ directories. CACHE_MODEL.md explains the restricted design model."]
(O/"REPORT.md").write_text("\n".join(lines)+"\n")
print(json.dumps(dict(primary_geometric_means=primary_gm,primary=[dict(case=x["case"]["name"],latency_ms=x["latency_ms"],ratios={k:v["median"] for k,v in x["ratios"].items()}) for x in primary],
 counts=record["counts"],numerical=record["numerical"],stride=[{k:v for k,v in x.items() if k!="processes"} for x in stride_summary]),indent=2))
