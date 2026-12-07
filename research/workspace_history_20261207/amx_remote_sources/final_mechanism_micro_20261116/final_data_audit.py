"""Audit frozen observations and paper evidence; never rerun measurements."""
from micro_common import *
P=R/"paper";V=O/"paper_revision"
summary_path=O/"MICRO_SUMMARY.json";summary=json.loads(summary_path.read_text())
source=json.loads((V/"SOURCE_UPDATED.json").read_text())
assert summary["complete"] and sha(summary_path)==source["micro_summary_sha256"]
D=O/summary["selected_cohort"];plan=json.loads((D/"plan.json").read_text())
assert plan["frozen_before_timing"] and sha(D/"plan.json")==summary["plan_sha256"]
for relative,digest in plan["hashes"].items():assert sha(R/relative)==digest,relative
gate=json.loads((D/"COHORT_GATE.json").read_text());assert gate["complete"] and gate["accepted"]
records=[]
for relative,digest in summary["raw_hashes"].items():
    assert sha(R/relative)==digest,relative
    record=json.loads((R/relative).read_text())
    assert record["complete"] and record["all_AA_pass"] and record["all_observers_within_limit"]
    assert record["plan_sha256"]==summary["plan_sha256"]
    assert any(w["rep"]==record["rep"] and w["sha256"]==digest and w["numeric_AA"] and w["observer_limit"] for w in gate["workers"])
    records.append(record)
assert len(records)==3
aa=[];overheads=[];bitwise=0;max_nrmse=0.0
def close(a,b):
    assert math.isclose(a,b,rel_tol=1e-11,abs_tol=1e-11),(a,b)
def phases(v):
    wins=sorted(enumerate(v["windows"]),key=lambda x:x[1]["median_ms"])
    wi,window=wins[len(wins)//2]
    samples=sorted(enumerate(window["samples"]),key=lambda x:x[1]["ms"])[1:3]
    counts=[sum(w[9] for w in sample["profile"]["workers"]) for _,sample in samples]
    assert all(n>0 for n in counts)
    values=[statistics.mean(sample["profile"]["phase_worker_sums_ms"][i]*1000/n for (_,sample),n in zip(samples,counts)) for i in range(13)]
    return wi,[n for n,_ in samples],counts,values
for record in records:
    for validation in record["validation"]:
        assert validation["aliased_state"] and validation["untouched_slots"]
        for target in ["output","state"]:
            own=validation["observer"][target];cross=validation["cross_to_full"][target]
            assert own["finite"] and own["bitwise"]
            assert cross["finite"] and cross["normalized_rms"]<.02
            max_nrmse=max(max_nrmse,cross["normalized_rms"])
        bitwise+=1
    for row in record["rows"]:
        assert row["all_AA_pass"] and row["chunk"]==plan["chunk"]
        target=next(c for c in summary["cases"] if c["case"]["name"]==row["case"]["name"])
        process=next(p for p in target["processes"] if p["rep"]==record["rep"])
        for arm in plan["arms"]:
            name=arm["name"]
            for suffix in ["A","B","profile"]:
                v=row["variants"][name+"_"+suffix]
                assert len(v["windows"])==plan["windows"]
                assert all(len(w["samples"])==plan["trials"] for w in v["windows"])
                close(v["median_ms"],statistics.median(w["median_ms"] for w in v["windows"]))
            numeric=statistics.median(row["variants"][name+"_"+s]["median_ms"] for s in ["A","B"])
            close(numeric,process["numeric_ms"][name])
            wi,indices,counts,values=phases(row["variants"][name+"_profile"])
            observed=process["profiles"][name]
            assert wi==observed["window"] and indices==observed["sample_indices"] and counts==observed["observed_chunk_head_counts"]
            expected=row["heads"]*math.ceil(row["case"]["lengths"][0]/plan["chunk"])
            assert all(n==expected for n in counts)
            for actual,saved in zip(values,observed["per_chunk_head_phase_us"]):close(actual,saved)
            control=row["AA"][name];assert control["pass"] and control["deviation"]<=plan["AA_limit"]
            aa.append(control["deviation"])
            observer=row["observer_overhead"][name];assert observer["within_diagnostic_limit"]
            overheads.append(observer["profile_to_numeric_ratio"])
        for arm in plan["arms"][1:]:
            name=arm["name"];ix=arm["phase_indices"]
            off=sum(process["profiles"][name]["per_chunk_head_phase_us"][i] for i in ix)
            full=sum(process["profiles"]["full"]["per_chunk_head_phase_us"][i] for i in ix)
            effect=process["effects"][name]
            close(off,effect["disabled_phase_us"]);close(full,effect["full_phase_us"])
            close(off/full,effect["phase_ratio_disabled_full"])
            close(process["numeric_ms"][name]/process["numeric_ms"]["full"],effect["operator_ratio_disabled_full"])
assert len(aa)==summary["AA_checks"]==24 and bitwise==summary["observer_bitwise_checks"]==36
close(max(aa),summary["max_AA_deviation"])
for actual,saved in zip([min(overheads),max(overheads)],summary["profile_numeric_ratio_range"]):close(actual,saved)
appendix=(P/"compact_appendix.source.tex").read_text()
names={"without_row_residency":("Row residency","Solve"),"without_coefficient_reuse":("Coefficient reuse","Coefficients"),"without_direct_BF16":("Direct BF16","Production/pack")}
for case in summary["cases"]:
    for effect in case["effects"]:
        n=effect["arm"]["name"];procs=[p["effects"][n] for p in case["processes"]]
        close(statistics.mean(p["disabled_phase_us"] for p in procs),effect["disabled_phase_us"])
        close(statistics.mean(p["full_phase_us"] for p in procs),effect["full_phase_us"])
        for key,field in [("phase_ratio_disabled_full","phase_speedup_geomean"),("operator_ratio_disabled_full","operator_speedup_geomean")]:
            close(math.exp(statistics.mean(math.log(p[key]) for p in procs)),effect[field])
        label,target=names[n]
        line=f"{case['case']['lengths'][0]:,} & {label} & {target} & {effect['disabled_phase_us']:.3f} & {effect['full_phase_us']:.3f} & {effect['operator_speedup_geomean']:.3f}"
        assert line in appendix,line
long=next(c for c in summary["cases"] if c["case"]["name"]=="L_B1")
long_bf16=next(e for e in long["effects"] if e["arm"]["name"]=="without_direct_BF16")["operator_speedup_geomean"]
assert long_bf16<1 and "0.988" in appendix
old=R/"reports/kda_system/tuned_amx_breakdown_20261116"
matched=json.loads((old/"BREAKDOWN_SUMMARY.json").read_text())
assert matched["complete"] and sha(old/"BREAKDOWN_SUMMARY.json")==source["matched_summary_sha256"]
for relative,digest in matched["raw_hashes"].items():assert sha(R/relative)==digest,relative
matched_plan=json.loads((old/matched["selected_cohort"]/"plan.json").read_text())
assert sha(old/matched["selected_cohort"]/"plan.json")==matched["plan_sha256"]
for relative,digest in matched_plan["hashes"].items():assert sha(R/relative)==digest,relative
for case in matched["cases"]:
    for arm in ["gpu","amx"]:
        close(sum(case[arm+"_groups_ms"].values()),case[arm+"_profile_total_ms"])
    close((case["gpu_groups_ms"]["correction"]-case["amx_groups_ms"]["correction"])/case["profile_gap_ms"],case["correction_share_of_observed_gap"])
for cohort in summary["cohort_dispositions"]:
    restored=json.loads((O/cohort["name"]/"ENVIRONMENT_RESTORED.json").read_text())
    assert restored["complete"] and all(all(check.values()) for check in restored["checks"].values())
matched_restored=json.loads((old/matched["selected_cohort"]/"ENVIRONMENT_RESTORED.json").read_text())
assert matched_restored["complete"] and all(all(check.values()) for check in matched_restored["checks"].values())
archive=json.loads((V/"ARCHIVE.json").read_text());assert archive["complete"]
for relative,digest in archive["files"].items():assert sha(V/"previous_paper"/relative)==digest,relative
generated=[k for k in archive["files"] if k.startswith("generated/")]
for relative in generated:assert sha(P/relative)==archive["files"][relative],relative
assert sha(P/"main.pdf")==source["old_pdf_sha256"]==sha(V/"previous_paper/main.pdf")
for relative,digest in source["sources"].items():assert sha(R/relative)==digest,relative
assert sha(S/"apply_paper.py")==source["reproduction_script_sha256"]
for name,script in [("FIGURE_RECEIPT.json","make_figure.py"),("CACHE_FIGURE_RECEIPT.json","make_cache_figure.py")]:
    rec=json.loads((O/name).read_text());assert rec["complete"] and sha(S/script)==rec["source_sha256"]
    for relative,digest in rec["files"].items():assert sha(R/relative)==digest,relative
figure=json.loads((O/"FIGURE_RECEIPT.json").read_text());assert figure["summary_sha256"]==sha(summary_path)
cache=json.loads((O/"CACHE_FIGURE_RECEIPT.json").read_text())
assert sha(R/"reports/kda_system/cache_tuning_20261111/stride_phase.csv")==cache["input_csv_sha256"]
assert sha(R/"reports/kda_system/cache_tuning_20261111/layout_phase/plan.json")==cache["layout_plan_sha256"]
audit={"complete":True,"utc":utc(),"selected_cohort":summary["selected_cohort"],
       "frozen_measurement_files_verified":len(plan["hashes"]),"matched_frozen_files_verified":len(matched_plan["hashes"]),
       "raw_records_verified":len(records),"matched_raw_records_verified":len(matched["raw_hashes"]),
       "archived_paper_files_verified":len(archive["files"]),"older_generated_results_preserved":len(generated),
       "numeric_AA_checks":len(aa),"numeric_AA_all_pass":True,"max_AA_deviation":max(aa),
       "bitwise_observer_checks":bitwise,"max_cross_arm_normalized_rms":max_nrmse,
       "phase_metrics_recomputed_from_raw":True,"complete_ratios_recomputed_from_raw":True,
       "matched_phase_sums_verified":True,"services_restored":True,
       "long_direct_BF16_complete_ratio_retained":long_bf16,
       "summary_sha256":sha(summary_path),"matched_summary_sha256":sha(old/"BREAKDOWN_SUMMARY.json"),
       "GPU_numeric_binary_sha256":sha(R/".cache/torch_extensions/kda_gpu_tuned_pad_20261112/kda_gpu_tuned_pad.so"),
       "AMX_numeric_binary_sha256":sha(R/".cache/torch_extensions/kda_cache_20261111/kda_cache.so"),
       "observer_binary_sha256":sha(R/".cache/torch_extensions/kda_cache_profile_20261111/kda_cache_profile.so"),
       "analysis_source_sha256":sha(S/"analyze.py"),"report_sha256":sha(O/"REPORT.md"),
       "source_receipt_sha256":sha(V/"SOURCE_UPDATED.json"),"audit_script_sha256":sha(Path(__file__))}
write(O/"FINAL_DATA_AUDIT.json",audit);print(json.dumps(audit,indent=2),flush=True)
