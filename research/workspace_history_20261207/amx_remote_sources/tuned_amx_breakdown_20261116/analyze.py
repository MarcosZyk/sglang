"""Additive critical-path accounting from a wholly accepted three-process cohort."""
from common_breakdown import *
GROUPS=["prepare","correction","state_readout","runtime_other"]
LABELS={"prepare":"Normalization and gates","correction":"Coefficients and correction construction",
        "state_readout":"State propagation and readout","runtime_other":"Call setup and remaining runtime"}
def representative(v):
    ordered=sorted(enumerate(v["windows"]),key=lambda z:z[1]["median_ms"])
    wi,win=ordered[len(ordered)//2]
    ordered_samples=sorted(enumerate(win["samples"]),key=lambda z:z[1]["ms"])
    n=len(ordered_samples);chosen=ordered_samples[n//2-1:n//2+1] if n%2==0 else [ordered_samples[n//2]]
    samples=[x[1] for x in chosen]
    phases=[statistics.mean(x["profile"]["phase_ms"][i] for x in samples) for i in range(len(samples[0]["profile"]["phase_ms"]))]
    total=statistics.mean(x["ms"] for x in samples)
    result={"phase_ms":phases,"total_ms":total,"other_ms":total-sum(phases),
            "window":wi,"sample_indices":[x[0] for x in chosen],
            "source_rule":"Average complete vectors of the central pair in the median-latency window."}
    if "critical_worker" in samples[0]["profile"]:
        result["critical_worker_ids"]=[x["profile"]["critical_worker"][3] for x in samples]
        result["critical_start_ms"]=statistics.mean(x["profile"]["critical_start_ms"] for x in samples)
        result["critical_off_cpu_ms"]=statistics.mean(x["profile"]["critical_off_cpu_ms"] for x in samples)
        result["workers"]=len(samples[0]["profile"]["workers"])
        result["phase_worker_sums_ms"]=[statistics.mean(x["profile"]["phase_worker_sums_ms"][i] for x in samples) for i in range(13)]
    return result
def groups(p,design):
    v=p["phase_ms"]
    if design=="gpu":
        d={"prepare":sum(v[:3]),"correction":sum(v[3:6]),"state_readout":sum(v[6:8]),"runtime_other":p["other_ms"]}
    else:
        d={"prepare":v[2],"correction":v[6]+v[7],
           "state_readout":sum(v[i] for i in [3,4,5,8,9,10,11,12]),
           "runtime_other":p["other_ms"]+v[0]+v[1]}
    assert abs(sum(d.values())-p["total_ms"])<1e-8
    return d
def numeric(row,prefix):
    return statistics.median(row["variants"][prefix+"_"+n]["median_ms"] for n in ["A","B"])
def memory(lengths,H=32,C=64):
    T=sum(lengths);nc=sum(math.ceil(n/C) for n in lengths);D=128;MiB=1024**2
    arrays={"Q/K normalized":4*T*H*D,"prefix":4*nc*H*C*D,"diagonal blocks":4*nc*H*C*16,
            "F and full inverse":4*nc*H*C*C,"U and Z":4*nc*H*C*D,
            "weighted keys and corrections":4*nc*H*C*D,"incoming state snapshots":2*nc*H*D*D}
    return {"chunks":nc,"allocation_bytes":arrays,"total_work_allocation_MiB":sum(arrays.values())/MiB,
            "UZ_MiB":arrays["U and Z"]/MiB,"snapshots_MiB":arrays["incoming state snapshots"]/MiB,
            "F_inverse_MiB":arrays["F and full inverse"]/MiB,
            "snapshot_minimum_write_read_MiB":4*nc*H*D*D/MiB,
            "AMX_explicit_scratch_KiB_per_worker":170.5,
            "small_grid":nc*H<=256,"inverse_block_dot_calls":nc*H*(4*3*8//6),
            "interpretation":"Logical Work buffer extents specified by frozen C64 source; reusable vector capacity can be larger. Snapshot write/read is a logical lower bound, not measured DRAM traffic. Inverse buffer is allocated but bypassed by small-grid recompute. Local AMX scratch has no sequence-length factor."}
cohorts=[]
for d in sorted(O.glob("confirm_*")):
    if not (d/"COHORT_GATE.json").exists():continue
    gate=json.loads((d/"COHORT_GATE.json").read_text())
    restored=json.loads((d/"ENVIRONMENT_RESTORED.json").read_text());assert restored["complete"]
    cohorts.append({"name":d.name,"accepted":gate["accepted"],"gate_sha256":sha(d/"COHORT_GATE.json"),
                    "restored_sha256":sha(d/"ENVIRONMENT_RESTORED.json"),"workers":gate["workers"]})
accepted=[x for x in cohorts if x["accepted"]];assert accepted,"No complete accepted cohort"
selected=accepted[0];D=O/selected["name"]
records=[json.loads((D/f"worker_c64_r{n}.json").read_text()) for n in range(3)]
plan=json.loads((D/"plan.json").read_text())
for f,h in plan["hashes"].items():assert sha(R/f)==h,f
assert all(r["complete"] and r["all_AA_pass"] and r["all_observers_within_limit"] for r in records)
cases=[]
for case in plan["cases"]:
    proc=[]
    for rec in records:
        row=next(x for x in rec["rows"] if x["case"]["name"]==case["name"])
        gp=representative(row["variants"]["gpu_profile"]);ap=representative(row["variants"]["amx_profile"])
        gg,ag=groups(gp,"gpu"),groups(ap,"amx")
        diff={k:gg[k]-ag[k] for k in GROUPS};total=gp["total_ms"]-ap["total_ms"]
        assert abs(sum(diff.values())-total)<1e-8
        q={"rep":rec["rep"],"gpu_numeric_ms":numeric(row,"gpu"),"amx_numeric_ms":numeric(row,"amx"),
           "gpu_profile":gp,"amx_profile":ap,"gpu_groups_ms":gg,"amx_groups_ms":ag,
           "difference_ms":diff,"profile_gap_ms":total,"correction_share_of_observed_gap":diff["correction"]/total,
           "normalized_gpu_groups":{k:v/gp["total_ms"] for k,v in gg.items()},
           "normalized_amx_groups":{k:v/gp["total_ms"] for k,v in ag.items()},
           "AA":row["AA"],"observer_overhead":row["observer_overhead"]}
        q["numeric_speedup"]=q["gpu_numeric_ms"]/q["amx_numeric_ms"]
        if "amx_C64_A" in row["variants"]:
            cp=representative(row["variants"]["amx_C64_profile"]);cn=numeric(row,"amx_C64")
            q.update(amx_C64_numeric_ms=cn,amx_C64_profile=cp,amx_C64_groups_ms=groups(cp,"amx"),
                     same_C64_flow_speedup=q["gpu_numeric_ms"]/cn,C64_to_C32_speedup=cn/q["amx_numeric_ms"],
                     flow_share_of_numeric_gap=(q["gpu_numeric_ms"]-cn)/(q["gpu_numeric_ms"]-q["amx_numeric_ms"]))
        proc.append(q)
    agg={"case":case,"processes":proc,"gpu_numeric_ms":statistics.median(x["gpu_numeric_ms"] for x in proc),
         "amx_numeric_ms":statistics.median(x["amx_numeric_ms"] for x in proc),
         "speedup_geomean":math.exp(statistics.mean(math.log(x["numeric_speedup"]) for x in proc)),
         "speedup_process_range":[min(x["numeric_speedup"] for x in proc),max(x["numeric_speedup"] for x in proc)],
         "gpu_profile_total_ms":statistics.mean(x["gpu_profile"]["total_ms"] for x in proc),
         "amx_profile_total_ms":statistics.mean(x["amx_profile"]["total_ms"] for x in proc),
         "gpu_groups_ms":{k:statistics.mean(x["gpu_groups_ms"][k] for x in proc) for k in GROUPS},
         "amx_groups_ms":{k:statistics.mean(x["amx_groups_ms"][k] for x in proc) for k in GROUPS},
         "normalized_gpu_groups":{k:statistics.mean(x["normalized_gpu_groups"][k] for x in proc) for k in GROUPS},
         "normalized_amx_groups":{k:statistics.mean(x["normalized_amx_groups"][k] for x in proc) for k in GROUPS},
         "memory":memory(case["lengths"])}
    agg["difference_ms"]={k:agg["gpu_groups_ms"][k]-agg["amx_groups_ms"][k] for k in GROUPS}
    agg["profile_gap_ms"]=agg["gpu_profile_total_ms"]-agg["amx_profile_total_ms"]
    agg["correction_share_of_observed_gap"]=agg["difference_ms"]["correction"]/agg["profile_gap_ms"]
    assert abs(sum(agg["difference_ms"].values())-agg["profile_gap_ms"])<1e-8
    if "amx_C64_numeric_ms" in proc[0]:
        agg.update(amx_C64_numeric_ms=statistics.median(x["amx_C64_numeric_ms"] for x in proc),
                   same_C64_flow_speedup_geomean=math.exp(statistics.mean(math.log(x["same_C64_flow_speedup"]) for x in proc)),
                   C64_to_C32_speedup_geomean=math.exp(statistics.mean(math.log(x["C64_to_C32_speedup"]) for x in proc)),
                   flow_share_of_numeric_gap=statistics.mean(x["flow_share_of_numeric_gap"] for x in proc))
    cases.append(agg)
over=[v["profile_to_numeric_ratio"] for c in cases for p in c["processes"] for v in p["observer_overhead"].values()]
aa=[v["deviation"] for c in cases for p in c["processes"] for v in p["AA"].values()]
summary={"complete":True,"utc":utc(),"selected_cohort":selected["name"],"cohort_dispositions":cohorts,
         "plan_sha256":sha(D/"plan.json"),"group_names":LABELS,"groups":GROUPS,"cases":cases,
         "numeric_geomean_speedup":math.exp(statistics.mean(math.log(x["speedup_geomean"]) for x in cases)),
         "observer_profile_numeric_ratio_range":[min(over),max(over)],"max_numeric_AA_deviation":max(aa),
         "bitwise_observer_checks":sum(len(r["observer_validation"]) for r in records),
         "phase_vector_aggregation":"One critical worker per AMX call, complete central-call vectors within the median window; arithmetic mean across three processes preserves additivity.",
         "scope":"New matched diagnosis on exact final numeric binaries, not subtraction of unrelated historical tables. Stage accounting explains where time changes, not independent counterfactual effects of every individual technique.",
         "raw_hashes":{str((D/f"worker_c64_r{n}.json").relative_to(R)):sha(D/f"worker_c64_r{n}.json") for n in range(3)}}
write(O/"BREAKDOWN_SUMMARY.json",summary)
lines=["# Tuned GPU-flow port versus AMX redesign: matched breakdown","",
       "The largest saving is correction construction: the GPU-flow port builds coefficients, a full inverse, and U/Z tables; the AMX design builds causal coefficients and solves the actual response directly.",
       "",f"Accepted cohort: {selected['name']}; three fresh processes, 64 balanced cores, H32/D128, exact final binaries. All {len(aa)} numeric A/A checks pass (maximum difference {max(aa):.2%}); all {summary['bitwise_observer_checks']} observer checks are bitwise equal for output and aliased state.",
       f"Observer/numeric median ratios range from {min(over):.4f} to {max(over):.4f}. Numeric speedup clocks use uninstrumented binaries. Profiles preserve their own complete call accounting.",
       "","| Workload | Tuned numeric ms | AMX numeric ms | Direct speedup |","|---|---:|---:|---:|"]
for c in cases:
    lines.append(f"| {c['case']['name']} {c['case']['lengths']} | {c['gpu_numeric_ms']:.3f} | {c['amx_numeric_ms']:.3f} | {c['speedup_geomean']:.2f}× |")
lines+=["","## Additive wall-time differences","",
        "Positive Δ means saved time; negative Δ means the redesign spends more time in that group. Times are arithmetic means of complete representative profile vectors, so each column sums to the observed call difference. They are profile clocks, separate from numeric clocks above.",
        "","| Workload | Preparation Δ ms | Correction construction Δ ms | State/readout Δ ms | Remaining runtime Δ ms | Total Δ ms |",
        "|---|---:|---:|---:|---:|---:|"]
for c in cases:
    d=c["difference_ms"];lines.append(f"| {c['case']['name']} | {d['prepare']:+.3f} | {d['correction']:+.3f} | {d['state_readout']:+.3f} | {d['runtime_other']:+.3f} | {c['profile_gap_ms']:+.3f} |")
for c in cases:
    if c["case"]["name"] not in ["M_B1","L_B1"]:continue
    lines+=["",f"### {c['case']['name']}: phase-level example","",
            "| Group | Tuned profile ms | AMX profile ms | Δ ms |","|---|---:|---:|---:|"]
    for k in GROUPS:lines.append(f"| {LABELS[k]} | {c['gpu_groups_ms'][k]:.3f} | {c['amx_groups_ms'][k]:.3f} | {c['difference_ms'][k]:+.3f} |")
    lines.append(f"| Total | {c['gpu_profile_total_ms']:.3f} | {c['amx_profile_total_ms']:.3f} | {c['profile_gap_ms']:+.3f} |")
    lines+=["",f"Correction construction accounts for {c['correction_share_of_observed_gap']:.1%} of the net observed gap. This group includes coefficient arithmetic on both sides; the difference is not pure inverse cost.",
            f"At the same C64, GPU-flow → AMX is {c['same_C64_flow_speedup_geomean']:.2f}×; AMX C64 → C32 gives another {c['C64_to_C32_speedup_geomean']:.2f}×. The same-C64 flow change accounts for {c['flow_share_of_numeric_gap']:.1%} of the numeric latency difference."]
lines+=["","## Mapping and architectural interpretation","",
        "GPU preparation is Q normalization, K normalization and gate prefix. Correction construction combines diagonal coefficients, inter coefficients/full inverse and U/Z recomputation. State/snapshots and the separate readout grid form state/readout.",
        "AMX preparation is local normalization/gates. Causal coefficients and the triangular response solve form correction construction. Incoming production/packing/shared GEMM, local readout/emission, and outgoing production/packing/decay/GEMM form state/readout. The shared incoming product serves both key prediction and query readout.",
        "Remaining runtime includes call setup, output initialization, scratch/chunk initialization and remaining start/join/return intervals. It is a measured residual; it does not label all remaining milliseconds as synchronization or allocation.",
        "GPU stage wall clocks are sequential. AMX owners overlap, so each call uses the complete phase vector of the latest-finishing worker, plus remaining whole-call time. Componentwise maxima from different owners would not be additive and are never used.",
        "The direct response solve removes the full inverse and globally transformed U/Z operands. Sharing incoming-memory projection replaces separately prepared state/readout paths. The AMX producer normalizes and exponentiates gates within whole-head owners, whereas GPU-flow normalization dispatches token/head rows over the full team and evaluates gate exponentials in later stages. The preparation-group difference reflects this changed work placement and concurrency.",
        "","## Explicit intermediate sizes","",
        "| Workload | U/Z MiB | Snapshot MiB | F/inverse MiB | Snapshot minimum write/read MiB |",
        "|---|---:|---:|---:|---:|---:|"]
for c in cases:
    m=c["memory"];lines.append(f"| {c['case']['name']} | {m['UZ_MiB']:.1f} | {m['snapshots_MiB']:.1f} | {m['F_inverse_MiB']:.1f} | {m['snapshot_minimum_write_read_MiB']:.1f} |")
lines+=["","These are source-derived buffer extents and logical interface volumes, not PMU-measured DRAM bytes. C32 AMX scratch is 170.5 KiB per active worker and does not grow with sequence length. Persistent state, inputs and output are common interfaces.",
        "","## Reproduction","",
        "Run bash research/kda_system/tuned_amx_breakdown_20261116/run_long.sh <new_cohort> to freeze a fresh plan, serialize project benchmarks, pause/restore only project standby containers, validate observers and run five geometries in three fresh processes.",
        "Raw calls, complete worker phase vectors, accepted/rejected gates, binary/source hashes and restoration receipts are retained here. Previously frozen sources, plans and research results remain unchanged.",
        "",f"Completed cohorts: {', '.join(x['name']+(' accepted' if x['accepted'] else ' rejected by cohort gate') for x in cohorts)}.",""]
(O/"REPORT.md").write_text("\n".join(lines))
print("BREAKDOWN SUMMARY",selected["name"],"numeric GM",round(summary["numeric_geomean_speedup"],4),"observer range",summary["observer_profile_numeric_ratio_range"],flush=True)
for c in cases:print(c["case"]["name"],"numeric",round(c["gpu_numeric_ms"],3),round(c["amx_numeric_ms"],3),"profile deltas",{k:round(v,3) for k,v in c["difference_ms"].items()},"correction share",round(c["correction_share_of_observed_gap"],3),flush=True)
