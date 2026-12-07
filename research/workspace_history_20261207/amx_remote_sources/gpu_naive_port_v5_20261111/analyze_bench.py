"""Numerical/control-gated analysis of the frozen fair CPU-port operator campaign."""
from pathlib import Path
import csv,datetime,hashlib,json,math,statistics
assert Path("/.dockerenv").exists()
R=Path("/workspace");S=R/"research/kda_system/gpu_naive_port_v5_20261111";O=R/"reports/kda_system/gpu_naive_port_v5_20261111/benchmark"
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
plan_path=O/"plan.json";plan=json.loads(plan_path.read_text());plan_sha=sha(plan_path)
for name,h in plan["hashes"].items():assert sha(R/name)==h,name
assert (O/"host_exit_code").read_text().strip()=="0"
assert json.loads((O/"ENVIRONMENT_RESTORED.json").read_text())["complete"]
assert json.loads((O/"WORKER_CLEANUP.json").read_text())["complete"]
during=json.loads((O/"containers_during.json").read_text());assert all(x["State"]["Paused"] for x in during if x["Name"]!="/amx-a3b-bench")
groups={};raw=[];files=[]
for cfg in plan["configs"]:
 path=O/f'worker_c{cfg["cores"]}_r{cfg["rep"]}.json';w=json.loads(path.read_text())
 assert w["complete"] and w["plan_sha256"]==plan_sha
 for key in ["affinity","last_affinity"]:
  assert len(w[key]["worker_cpus"])==cfg["cores"] and all(x==1 for x in w[key]["worker_affinity_counts"])
 files.append(path)
 for row in w["rows"]:
  name=row["case"]["name"] if row["boundary"]=="complete_prefill_KDA" else "decode_B"+str(row["B"])
  key=(row["boundary"],name,cfg["cores"]);groups.setdefault(key,[]).append((cfg["rep"],row))
  for label,var in row["variants"].items():
   for wi,window in enumerate(var["windows"]):
    for ci,latency in enumerate(window["all_core_ms"]):
     raw.append(dict(boundary=row["boundary"],case=name,cores=cfg["cores"],rep=cfg["rep"],variant=label,window=wi,call=ci,core_ms=latency,cycle_ms=window["all_cycle_ms"][ci] if window["all_cycle_ms"] else "",source_ids=json.dumps(row.get("case",{}).get("source_ids",[]))))
assert len(groups)==plan["expected_geometry_cells"]
summary=[];profiles=[]
for (boundary,name,cores),instances in groups.items():
 assert len(instances)==plan["independent_repetitions"]
 labels=list(instances[0][1]["variants"]);baselines=[];per_label={x:[] for x in labels};paired={x:[] for x in labels[2:]};AA=[];processes=[];max_error=0.
 for rep,row in sorted(instances):
  wa=row["variants"]["naive_A"]["windows"];wb=row["variants"]["naive_B"]["windows"]
  bb=[(a["median_core_ms"]+b["median_core_ms"])/2 for a,b in zip(wa,wb)]
  baselines.extend(bb);aa=statistics.median(a["median_core_ms"]/b["median_core_ms"] for a,b in zip(wa,wb));AA.append(aa)
  proc=dict(rep=rep,baseline_ms=statistics.median(bb),AA=aa,variants={})
  for label,var in row["variants"].items():
   ms=[x["median_core_ms"] for x in var["windows"]];per_label[label].extend(ms)
   if label in paired:
    ratio=statistics.median(bb[i]/ms[i] for i in range(len(bb)));paired[label].append(ratio)
    proc["variants"][label]=dict(median_ms=statistics.median(ms),paired_speedup=ratio)
  processes.append(proc)
  for val in row["validation"].values():
   assert val["output"]["finite"] and val["state"]["finite"] and val["output"]["normalized_rms"]<.03 and val["state"]["normalized_rms"]<.03
   max_error=max(max_error,val["output"]["normalized_rms"],val["state"]["normalized_rms"])
  if "naive_profile" in row:
   profile=row["naive_profile"];profiles.append(dict(case=name,cores=cores,rep=rep,phase_names=profile["phase_names"],median_phase_ms=[statistics.median(s["phase_ms"][i] for s in profile["samples"]) for i in range(8)],median_wall_ms=statistics.median(s["wall_ms"] for s in profile["samples"])))
 baseline=statistics.median(baselines);variants={}
 for label in paired:
  latency=statistics.median(per_label[label]);variants[label]=dict(median_ms=latency,speedup=baseline/latency,latency_reduction_percent=100*(1-latency/baseline),paired_speedup_median=statistics.median(paired[label]),paired_speedup_min=min(paired[label]),paired_speedup_max=max(paired[label]))
 sample=instances[0][1];dev=max(abs(x-1) for x in AA)
 summary.append(dict(boundary=boundary,case=name,cores=cores,heads=sample["heads"],baseline_median_ms=baseline,variants=variants,AA_process_ratios=AA,AA_max_process_deviation_percent=dev*100,accepted_relative_comparison=dev<=plan["controls"]["AA_max_process_deviation_limit"],output_state_max_normalized_rms=max_error,lengths=sample.get("case",{}).get("lengths"),B=sample.get("B",len(sample.get("case",{}).get("lengths",[]))),source_ids=sample.get("case",{}).get("source_ids",[]),processes=processes))
summary.sort(key=lambda x:(x["boundary"],x["case"],x["cores"]))
main=[x for x in summary if x["cores"]==64];prefill=[x for x in main if x["boundary"]=="complete_prefill_KDA"];decode=[x for x in main if x["boundary"]=="complete_decode_KDA"]
geo=math.exp(statistics.mean(math.log(x["variants"]["amx_C64"]["speedup"]) for x in prefill))
result=dict(complete=True,utc=datetime.datetime.now(datetime.timezone.utc).isoformat(),geometry_cells=len(summary),fresh_processes=len(files),all_numerical_checks_passed=True,accepted_cells=sum(x["accepted_relative_comparison"] for x in summary),main64_cells=len(main),main64_accepted=sum(x["accepted_relative_comparison"] for x in main),main64_prefill_C64_geomean_speedup=geo,all_main64_prefill_controls_passed=all(x["accepted_relative_comparison"] for x in prefill),cells=summary,profiles=profiles,source_sha256=sha(S/"kda_gpu_port_v5.cpp"),binary_sha256=sha(R/".cache/torch_extensions/kda_gpu_port_v5_20261111/kda_gpu_port_v5.so"),plan_sha256=plan_sha,raw_file_sha256={p.name:sha(p) for p in files},scope=plan["scope"],aggregation="Headline ratio = median window baseline latency / median window candidate latency across three fresh processes; each baseline window averages identical A/A paths. Also preserve the median/min/max of per-process window-paired ratios. Raw calls are not treated as independent process repetitions.")
(O/"analysis.json").write_text(json.dumps(result,indent=2)+"\n")
with (O/"latency_samples.csv").open("w") as f:
 writer=csv.DictWriter(f,fieldnames=list(raw[0]));writer.writeheader();writer.writerows(raw)
with (O/"latency_summary.csv").open("w") as f:
 writer=csv.writer(f);writer.writerow(["boundary","case","cores","baseline_ms","AMX_C64_ms","AMX_C64_speedup","paired_C64_min","paired_C64_max","AMX_C32_ms","AMX_C32_speedup","AA_deviation_percent","accepted"])
 for x in summary:
  c=x["variants"]["amx_C64"];z=x["variants"].get("amx_C32",{})
  writer.writerow([x["boundary"],x["case"],x["cores"],x["baseline_median_ms"],c["median_ms"],c["speedup"],c["paired_speedup_min"],c["paired_speedup_max"],z.get("median_ms",""),z.get("speedup",""),x["AA_max_process_deviation_percent"],x["accepted_relative_comparison"]])
with (O/"phase_summary.csv").open("w") as f:
 writer=csv.writer(f);writer.writerow(["case","cores","rep","phase","median_ms","scope"])
 for x in profiles:
  for name,ms in zip(x["phase_names"],x["median_phase_ms"]):writer.writerow([x["case"],x["cores"],x["rep"],name,ms,"Separate observer-instrumented profile; excluded from denominator"])
lines=["# Fair GPU-dataflow CPU port versus AMX KDA redesign","","The baseline is our CPU port of SGLang v0.5.23 FLA/Triton KDA, pinned to commit 297e54fd105e974cdf401e5b4d20253a22c16f90. It retains GPU phases, C64, 16-token blocks, global BF16 intermediates, the full inverse and the original small-grid fusion condition. Stock BF16 AMX products and AVX-512 ATen reductions/exp are enabled with the same compiler capability as the candidate.","",f'{len(summary)} distinct geometry/core cells, {len(files)} fresh processes, three repetitions each. All numerical checks passed; {result["accepted_cells"]}/{len(summary)} cells pass the prespecified 5% maximum per-process A/A deviation gate.',"",plan["scope"],"","## Complete KDA core at64 cores","","| Workload | GPU-dataflow CPU port (ms) | AMX C64 (ms) | Same-C64 speedup | AMX C32 speedup | A/A deviation |","|---|---:|---:|---:|---:|---:|"]
for x in prefill+decode:
 c=x["variants"]["amx_C64"];z=x["variants"].get("amx_C32");sensitivity=f'{z["speedup"]:.3f}x' if z else "—"
 flag="" if x["accepted_relative_comparison"] else " (repeat required)"
 lines.append(f'| {x["case"]} | {x["baseline_median_ms"]:.4f} | {c["median_ms"]:.4f} | {c["speedup"]:.3f}x | {sensitivity} | {x["AA_max_process_deviation_percent"]:.2f}%{flag} |')
lines += ["",f'Across the five prespecified64-core prefill geometries, the same-C64 geometric-mean ratio is {geo:.3f}x. All five corresponding A/A controls passed: {result["all_main64_prefill_controls_passed"]}. Rejected control cells remain visible and are not accepted architectural claims.',"","Primary C64 keeps chunk size fixed. C32 is a separate configuration-sensitivity arm at64 cores, measured on every prefill geometry; no best-of-two policy is inferred. Decode keeps the full model worker team fixed and includes20 rotating state pools plus real ATen predecessor/successor calls. Caller8 is not part of this campaign.","","## What the comparison isolates","","BF16 dtype preservation, standard SIMD capability, library packing constraints, gate/beta activation, state-pool correctness and CPU placement belong to the CPU port's ordinary execution requirements. The candidate changes KDA's ownership and lifetime: local preparation/consumption, the direct state-dependent residual solve, custom producer/state packing, state/readout streaming and fused SIMD recurrence. SOURCE_MAPPING.md names the corresponding GPU code for each stage.","","The final port passes27 independent numerical/API checks,34 primitive/trained agreement checks and20 shared SGLang adapter checks. Every measured geometry additionally checks outputs and persistent FP32 state against the port.","","## Core scaling","","| Case | Cores | CPU port (ms) | AMX C64 (ms) | Speedup | A/A gate |","|---|---:|---:|---:|---:|---|"]
for x in summary:
 if x["case"] not in ["M_B1","M_B4_ragged","decode_B4"]:continue
 c=x["variants"]["amx_C64"]
 lines.append(f'| {x["case"]} | {x["cores"]} | {x["baseline_median_ms"]:.4f} | {c["median_ms"]:.4f} | {c["speedup"]:.3f}x | {"pass" if x["accepted_relative_comparison"] else "repeat required"} |')
lines += ["","## Reproducibility","","latency_samples.csv preserves each raw core/cycle call; latency_summary.csv includes relative ratios and per-process ranges. phase_summary.csv and analysis.json preserve eight separate baseline phases, observed outside the uninstrumented core comparison. Stage times are diagnostics rather than hardware cache-counter or causal-intervention evidence.","","The plan freezes source, binaries, compiler flags, workload IDs and actual worker placement. The shared pipeline flock was acquired before pausing overlapping project services and retained through cleanup. ENVIRONMENT_RESTORED.json verifies their initial running/pause states were restored.","","V2 measurements remain measurements of their older binaries. Their extra dtype copies and missing standard SIMD capability are ordinary port repairs, excluded from the final contribution. The current results are neither GPU hardware timings nor complete-model/E2E SLO claims."]
(O/"REPORT.md").write_text("\n".join(lines)+"\n")
print("FINAL FAIR PORT ANALYSIS",json.dumps(dict(cells=len(summary),accepted=result["accepted_cells"],main64_accepted=result["main64_accepted"],prefill_geomean=geo,main64=main)),flush=True)
