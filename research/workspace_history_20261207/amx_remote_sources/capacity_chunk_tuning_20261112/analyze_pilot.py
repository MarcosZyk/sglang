"""Summarize diagnostic evidence and freeze a small mechanistic confirmation set."""
from capacity_common import *
import csv
assert not (O/"PILOT_SUMMARY.json").exists()
P=O/"pilot";plan=json.loads((P/"plan.json").read_text());assert json.loads((P/"ENVIRONMENT_RESTORED.json").read_text())["complete"]
for f,h in plan["hashes"].items():assert sha(R/f)==h,f
workers=[json.loads(f.read_text()) for f in sorted(P.glob("worker_*.json"))]
assert len(workers)==5 and all(w["complete"] for w in workers)
rows=[r for w in workers for r in w["rows"]];assert len(rows)==65
data=[]
for r in rows:
    v=r["candidate"];p=v["parameters"];pr=r["profiles"]["samples"]
    phases=[statistics.median(s["phase_ms"][i] for s in pr) for i in range(8)]
    cpus=[statistics.median(s["phase_process_cpu_ms"][i] for s in pr) for i in range(8)]
    phasesum=sum(phases);clocks=r["variants"]
    data.append({"case":r["case"],"candidate_id":v["id"],"labels":v["labels"],"parameters":p,"counts":v["counts"],"local_capacity":v["local_capacity"],
                 "anchor_ms":clocks["anchor"]["median_ms"],"candidate_ms":clocks["candidate"]["median_ms"],"amx_ms":clocks["amx"]["median_ms"],
                 "anchor_to_candidate":r["anchor_to_candidate"],"candidate_to_amx":r["candidate_to_amx"],
                 "phase_ms":dict(zip(PHASES,phases)),"phase_process_cpu_ms":dict(zip(PHASES,cpus)),
                 "phase_effective_cores":{k:cpu/wall if wall>0 else 0 for k,cpu,wall in zip(PHASES,cpus,phases)},
                 "preparation_ms":sum(phases[3:6]),"preparation_cpu_ms":sum(cpus[3:6]),"preparation_fraction":sum(phases[3:6])/phasesum,
                 "median_minor_faults":{k:statistics.median(s["minor_faults"] for s in x["samples"]) for k,x in clocks.items()},
                 "max_validation_rms":max(e[s]["normalized_rms"] for e in r["validation"].values() for s in ["output","state"])})
summary={"complete":True,"diagnostic_only":True,"utc":utc(),"cases":len(plan["cases"]),"variants":len(rows),"results":data,
         "phase_interpretation":"Preparation combines diagonal/inter+inverse/recompute phases3-5: original GPU small-grid rule may fuse them. Raw phase costs cannot isolate inverse from coefficients, conversions, scratch allocation, or fused recomputation.",
         "cache_interpretation":"L2 working-set sizes are analytical active-array estimates. No cache-miss counters were measured.",
         "task_interpretation":"Prefix/preparation/readout tasks derive from chunk*head; state tasks derive independently from sequence*head*value_tile. Matching P can increase cubic full-inverse work and quadratic intermediates.",
         "hashes":{str(f.relative_to(R)):sha(f) for f in [P/"plan.json",P/"ENVIRONMENT_RESTORED.json",*sorted(P.glob("worker_*.json")),S/"analyze_pilot.py"]}}
write(O/"PILOT_SUMMARY.json",summary)
fields=["case","L","B","H","P","C","state_tile","prep_jobs","state_jobs","inverse_estimate_bytes","recompute_estimate_bytes","anchor_ms","candidate_ms","amx_ms","anchor_to_candidate","preparation_ms","state_ms","prep_cpu_ms","prep_effective_cores","minor_faults"]
with (O/"PILOT_LATENCIES.csv").open("w") as f:
    w=csv.DictWriter(f,fieldnames=fields);w.writeheader()
    for r in data:
        c=r["case"];w.writerow({"case":c["name"],"L":"+".join(map(str,c["lengths"])),"B":len(c["lengths"]),"H":c["heads"],"P":c["cores"],
            "C":r["parameters"]["chunk"],"state_tile":r["parameters"]["state_tile"],"prep_jobs":r["counts"]["jobs"]["inter-coefficients + inverse"],"state_jobs":r["counts"]["jobs"]["state + snapshots"],
            "inverse_estimate_bytes":r["local_capacity"]["inverse_active_estimate"],"recompute_estimate_bytes":r["local_capacity"]["recompute_active_estimate"],
            **{k:r[k] for k in ["anchor_ms","candidate_ms","amx_ms","anchor_to_candidate","preparation_ms"]},
            "state_ms":r["phase_ms"]["state + snapshots"],"prep_cpu_ms":r["preparation_cpu_ms"],
            "prep_effective_cores":r["preparation_cpu_ms"]/r["preparation_ms"],"minor_faults":r["median_minor_faults"]["candidate"]})
wanted={"S_H32_P64":["C48_S64","C96_S64","C176_S64"],
        "M_H32_P64":["C64_S64","C176_S64","C656_S64"],"L_H32_P64":["C64_S64"],
        "M_H8_P64":["C64_S16","C176_S16","C176_S64"],"M_B4_H32_P64":["C64_S128"],
        "M_H32_P32":["C64_S128","C1296_S64"],"M_H32_P48":["C656_S64"],"M_H32_P80":["C432_S64"],
        "M_H32_P96":["C112_S64","C432_S64"]}
chosen=[]
for c in plan["cases"]:
    selected=[v for v in c["variants"] if v["id"] in wanted[c["name"]]]
    assert len(selected)==len(wanted[c["name"]])
    chosen.append({**{k:c[k] for k in ["name","cores","heads","lengths"]},"variants":selected})
choice={"complete":True,"frozen_before_confirmation":True,"utc":utc(),"cases":chosen,"geometry_count":len(chosen),
        "parameter_geometry_contrasts":sum(len(c["variants"]) for c in chosen),"independent_processes":3,
        "selection":"Confirm short-C48/C96 and exact-P C176; medium C64,4P C176,and exact-P C656; long C64 control. H8 tests separate state matching and chunk matching; B4 tests state matching (minimum owners128>P64). Core32/48/80/96 test exact/closest-P chunk plus promising state or4P alternatives. Giant long-input C3424 remains a diagnostic failure case; do not waste repeated confirmation on its ~1.8s cost.",
        "benchmark_gates":{"windows":7,"trials":4,"warmups":1,"AA_limit":.05,"cohort":"Reject and replace the full three-process core/geometry/parameter cohort if any A/A pair fails. Preserve rejected raw records. Never select just a convenient process."},
        "reference_selection":"Among accepted confirmed variants and the C64 anchor, use geometric mean of direct within-process ratios. Treat improvements smaller than5% as tied and retain C64. Per-case selection is explicitly tuned, not a theoretical upper bound.",
        "pilot_sha256":sha(O/"PILOT_SUMMARY.json"),"plan_sha256":sha(P/"plan.json")}
assert not (O/"CONFIRM_SELECTION.json").exists();write(O/"CONFIRM_SELECTION.json",choice)
for case in ["S_H32_P64","M_H32_P64","L_H32_P64","M_H8_P64"]:
    selected=[r for r in data if r["case"]["name"]==case and any(x=="target_1P" for x in r["labels"])]
    for r in selected:print(case,r["candidate_id"],"jobs",r["counts"]["jobs"]["inter-coefficients + inverse"],
                          "ms",r["anchor_ms"],r["candidate_ms"],"prep",r["preparation_ms"],
                          "effective cores",r["preparation_cpu_ms"]/r["preparation_ms"],"faults",r["median_minor_faults"]["candidate"],flush=True)
print("FROZEN CONFIRMATION",len(chosen),"geometries",choice["parameter_geometry_contrasts"],"contrasts x3 processes",flush=True)
