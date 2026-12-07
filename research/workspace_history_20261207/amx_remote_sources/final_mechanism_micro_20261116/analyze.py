"""Final-C32 target-phase microbenchmarks and complete-operator deletion effects."""
from micro_common import *
def numeric(row,arm):return statistics.median(row["variants"][arm+"_"+x]["median_ms"] for x in ["A","B"])
def phase_summary(v):
    wins=sorted(enumerate(v["windows"]),key=lambda x:x[1]["median_ms"]);wi,w=wins[len(wins)//2]
    samples=sorted(enumerate(w["samples"]),key=lambda x:x[1]["ms"])[1:3]
    chunks=[sum(x[9] for x in s["profile"]["workers"]) for _,s in samples];assert all(x>0 for x in chunks)
    phase_us=[statistics.mean(s["profile"]["phase_worker_sums_ms"][i]*1000/n for (_,s),n in zip(samples,chunks)) for i in range(13)]
    return {"per_chunk_head_phase_us":phase_us,"window":wi,"sample_indices":[x[0] for x in samples],
            "mean_profile_call_ms":statistics.mean(x[1]["ms"] for x in samples),"observed_chunk_head_counts":chunks}
cohorts=[]
for d in sorted(O.glob("confirm_*")):
    if not (d/"COHORT_GATE.json").exists():continue
    gate=json.loads((d/"COHORT_GATE.json").read_text());restore=json.loads((d/"ENVIRONMENT_RESTORED.json").read_text());assert restore["complete"]
    cohorts.append({"name":d.name,"accepted":gate["accepted"],"gate_sha256":sha(d/"COHORT_GATE.json"),"restore_sha256":sha(d/"ENVIRONMENT_RESTORED.json")})
accepted=[x for x in cohorts if x["accepted"]];assert accepted,"No accepted complete cohort"
D=O/accepted[0]["name"];plan=json.loads((D/"plan.json").read_text())
for f,h in plan["hashes"].items():assert sha(R/f)==h,f
records=[json.loads((D/f"worker_c64_r{n}.json").read_text()) for n in range(3)]
assert all(x["complete"] and x["all_AA_pass"] and x["all_observers_within_limit"] for x in records)
cases=[]
for c in plan["cases"]:
    procs=[];results=[]
    for rec in records:
        row=next(x for x in rec["rows"] if x["case"]["name"]==c["name"])
        nums={a["name"]:numeric(row,a["name"]) for a in ARMS}
        phases={a["name"]:phase_summary(row["variants"][a["name"]+"_profile"]) for a in ARMS}
        p={"rep":rec["rep"],"numeric_ms":nums,"profiles":phases,"AA":row["AA"],"observer_overhead":row["observer_overhead"],"effects":{}}
        for a in ARMS[1:]:
            n=a["name"];ix=a["phase_indices"]
            off=sum(phases[n]["per_chunk_head_phase_us"][i] for i in ix)
            full=sum(phases["full"]["per_chunk_head_phase_us"][i] for i in ix)
            p["effects"][n]={"disabled_phase_us":off,"full_phase_us":full,"phase_ratio_disabled_full":off/full,
                              "operator_ratio_disabled_full":nums[n]/nums["full"]}
        procs.append(p)
    for a in ARMS[1:]:
        n=a["name"];es=[p["effects"][n] for p in procs];pr=[e["phase_ratio_disabled_full"] for e in es];nr=[e["operator_ratio_disabled_full"] for e in es]
        results.append({"arm":a,"disabled_phase_us":statistics.mean(e["disabled_phase_us"] for e in es),
                        "full_phase_us":statistics.mean(e["full_phase_us"] for e in es),
                        "phase_speedup_geomean":math.exp(statistics.mean(math.log(x) for x in pr)),"phase_ratio_process_range":[min(pr),max(pr)],
                        "operator_speedup_geomean":math.exp(statistics.mean(math.log(x) for x in nr)),"operator_ratio_process_range":[min(nr),max(nr)],
                        "disabled_numeric_ms":statistics.median(p["numeric_ms"][n] for p in procs),
                        "full_numeric_ms":statistics.median(p["numeric_ms"]["full"] for p in procs)})
    cases.append({"case":c,"processes":procs,"effects":results})
aa=[x["deviation"] for c in cases for p in c["processes"] for x in p["AA"].values()]
over=[x["profile_to_numeric_ratio"] for c in cases for p in c["processes"] for x in p["observer_overhead"].values()]
summary={"complete":True,"utc":utc(),"selected_cohort":accepted[0]["name"],"plan_sha256":sha(D/"plan.json"),
         "cohort_dispositions":cohorts,"cases":cases,"max_AA_deviation":max(aa),"AA_checks":len(aa),
         "observer_bitwise_checks":sum(len(r["validation"]) for r in records),"profile_numeric_ratio_range":[min(over),max(over)],
         "phase_definition":"Mean elapsed target-phase time per actual chunk/head, summing workers and dividing by their observed chunk counts. Complete central-call vectors in each median-latency window; no maxima from different workers.",
         "comparison":"Final v13 vs one disabled technique at C32/mode7/lowflags31; numeric complete calls use the unchanged kda_cache.so.",
         "raw_hashes":{str((D/f"worker_c64_r{n}.json").relative_to(R)):sha(D/f"worker_c64_r{n}.json") for n in range(3)}}
write(O/"MICRO_SUMMARY.json",summary)
lines=["# Final AMX/C32 mechanism microbenchmarks","",
       "The target stages respond to register and operand organization, while their complete-operator effect follows the fraction of execution they occupy.",
       "",f"Accepted cohort {summary['selected_cohort']}: three fresh 64-core processes, H32/D128, two trained-input geometries. All {len(aa)} numeric A/A checks pass (max {max(aa):.2%}); all {summary['observer_bitwise_checks']} observer checks are bitwise equal. Profile/numeric ratios: {min(over):.4f}–{max(over):.4f}.",
       "","| Input tokens | Technique | Target phase off/full (µs per chunk/head) | Target gain | Complete latency off/full (ms) | Complete gain |",
       "|---:|---|---:|---:|---:|---:|"]
for c in cases:
    for e in c["effects"]:
        lines.append(f"| {c['case']['lengths'][0]} | {e['arm']['disabled']} | {e['disabled_phase_us']:.3f} / {e['full_phase_us']:.3f} | {e['phase_speedup_geomean']:.2f}× | {e['disabled_numeric_ms']:.3f} / {e['full_numeric_ms']:.3f} | {e['operator_speedup_geomean']:.3f}× |")
lines+=["","All controls retain ownership, direct response solving, matrix support, output initialization, and the same ordinary fixes. Only one selected variant bit is disabled: v13→v12 for row residency, v13→v9 for coefficient reuse, and v13→v5 for direct incoming BF16.",
        "","The row-residency control reloads/stores the current correction row during each feedback step; v13 retains eight FP32 vector accumulators. Its C32 correction table occupies 16 KiB. Coefficient reuse retains query/key/decay vectors across token pairs.",
        "Direct BF16 production removes the intermediate FP32 incoming table. The measured target includes producer and packing phases together because conversion changes location. At C32/D128 the eliminated 2C×D FP32 table is 32 KiB; one write and read of that table is 64 KiB of logical traffic per full chunk/head.",
        "","Phase ratios and complete-call ratios are separate measurements. The individual controls show marginal effects with the other techniques enabled; their ratios are not multiplied into a synthetic combined speedup. The trained inputs, ordinary fixes and selected chunk are identical for every arm.",
        "","The published tuned-GPU-flow versus AMX breakdown establishes the overall architectural gain. These within-AMX component controls explain local register and operand effects. Prior frozen results remain intact.",
        "","Driver: research/kda_system/final_mechanism_micro_20261116/run_campaign.sh <new_cohort>. Raw phase vectors, sources, binary hashes and service-restoration receipts are retained in this directory.",""]
(O/"REPORT.md").write_text("\n".join(lines))
print("FINAL MICRO",summary["selected_cohort"],"AA",len(aa),"max",round(max(aa),4),"observer checks",summary["observer_bitwise_checks"],flush=True)
for c in cases:
    for e in c["effects"]:print(c["case"]["name"],e["arm"]["name"],"phase",round(e["phase_speedup_geomean"],3),"operator",round(e["operator_speedup_geomean"],3),"phaseus",round(e["disabled_phase_us"],3),round(e["full_phase_us"],3),flush=True)
