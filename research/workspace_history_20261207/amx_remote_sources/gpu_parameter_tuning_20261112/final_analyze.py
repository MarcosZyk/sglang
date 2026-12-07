"""Aggregate direct three-arm pairs, replacing entire rejected cohorts."""
from padded_common import *
import csv
a=argparse.ArgumentParser();a.add_argument("repeat_stage");args=a.parse_args()
gm=lambda xs:math.exp(statistics.mean(math.log(v) for v in xs))
checked={};stages=["confirm",args.repeat_stage]
def check(items):
    for name,h in items.items():
        actual=checked.setdefault(name,sha(R/name))
        assert actual==h,name
def load_campaign(stage):
    P=O/stage;plan=json.loads((P/"plan.json").read_text())
    assert json.loads((P/"ENVIRONMENT_RESTORED.json").read_text())["complete"]
    check(plan["hashes"])
    data={}
    for config in plan["configs"]:
        f=P/f'worker_c{config["cores"]}_r{config["rep"]}.json'
        x=json.loads(f.read_text())
        assert x["complete"] and x["plan_sha256"]==sha(P/"plan.json")
        for row in x["rows"]:
            cell=(config["cores"],row["case"]["name"])
            data.setdefault(cell,[]).append({"rep":config["rep"],"cohort":stage,"record":str(f.relative_to(R)),"row":row})
    return plan,data
original_plan,original=load_campaign("confirm")
repeat_plan,repeated=load_campaign(args.repeat_stage)
assert set(repeated)=={(96,"M_B4_ragged")}
assert repeat_plan["parameters"]==original_plan["parameters"]
assert all(repeat_plan[k]==original_plan[k] for k in ["windows","trials","warmups","AA_limit","seed"])
assert not all(x["row"]["all_AA_pass"] for x in original[(96,"M_B4_ragged")])
assert sorted(x["rep"] for x in repeated[(96,"M_B4_ragged")])==[0,1,2]
failures=[{"cores":cell[0],"case":cell[1],"failed_reps":[x["rep"] for x in rows if not x["row"]["all_AA_pass"]]} for cell,rows in repeated.items() if not all(x["row"]["all_AA_pass"] for x in rows)]
write(O/args.repeat_stage/"REPEAT_ACCEPTANCE.json",{"complete":not failures,"utc":utc(),"failures":failures,"whole_cohort_replacement":True})
if failures:
    print("REPEAT COHORT REJECTED",json.dumps(failures,indent=2));raise SystemExit(3)
used=dict(original);used.update(repeated)
cells=[]
for (cores,name),rows in sorted(used.items()):
    assert sorted(x["rep"] for x in rows)==[0,1,2]
    assert all(x["row"]["all_AA_pass"] for x in rows),(cores,name)
    latency={prefix:statistics.median(pair_median(x["row"],prefix) for x in rows) for prefix in ["default","tuned","amx"]}
    ratios={}
    for ratio in ["default_to_tuned","tuned_to_amx","default_to_amx"]:
        vals=[x["row"][ratio] for x in rows]
        ratios[ratio]={"median":statistics.median(vals),"min":min(vals),"max":max(vals),"per_process":vals}
    cells.append({"cores":cores,"case":rows[0]["row"]["case"],"latency_ms":latency,"ratios":ratios,"all_AA_pass":True,"processes":rows})
assert len(cells)==13
primary=[next(x for x in cells if x["cores"]==64 and x["case"]["name"]==case["name"]) for case in CASES]
frontend=json.loads((O/"SGLANG_FRONTEND_VALIDATION.json").read_text())
assert frontend["complete"] and frontend["check_count"]==8
check(frontend["hashes"])
selected=json.loads((O/"SELECTED_PARAMETERS.json").read_text())
assert selected["complete"] and selected["frozen_before_final_confirmation"]
check(selected["evidence_hashes"])
worst=max(err["normalized_rms"] for cell in cells for x in cell["processes"] for arm in x["row"]["validation"].values() for err in arm.values())
evidence=[O/"SELECTED_PARAMETERS.json",O/"SGLANG_FRONTEND_VALIDATION.json",O/"FIRST_CONFIRMATION.json"]
for stage in stages:
    P=O/stage;evidence.extend([P/"plan.json",P/"ENVIRONMENT_RESTORED.json"]);evidence.extend(sorted(P.glob("worker_*.json")))
summary={"complete":True,"utc":utc(),"cells":cells,"primary":primary,"failures":[],
    "GM":{ratio:gm(x["ratios"][ratio]["median"] for x in primary) for ratio in ["default_to_tuned","tuned_to_amx","default_to_amx"]},
    "selected":selected,
    "counts":{"distinct_geometry_core_cells":13,"accepted_process_observations":39,"attempted_process_observations":42,"initial_processes":15,"repeat_processes":3,"distinct_searched_parameters":151,"shortlisted_parameters":14},
    "numerical":{"largest_benchmark_normalized_rms":worst,"frontend_checks":8},
    "excluded_cohorts":[{"cores":96,"case":"M_B4_ragged","cohort":"confirm","replicas":[0,1,2],"reason":"Original rep0 A/A exceeds the frozen5% limit; replace all three processes and all three implementations."}],
    "repeated_cohort":args.repeat_stage,"aggregation":"Latency: median of three process pair-medians. Speedup: median of three same-process ratios. GM: five prescribed64-core cases. All accepted A/A gates<=5%; all three members of rejected cell cohort excluded.",
    "scope":"Complete fresh-state KDA operator, trained A3B projected operands with ServeGen geometry. Same AMX CPU, ordinary execution support and outputs; one fixed parameter-only GPU-flow port versus one fixed architectural AMX design.",
    "evidence_hashes":{str(p.relative_to(R)):sha(p) for p in evidence},
    "frozen_hashes_verified":len(checked)}
write(O/"AGGREGATE.json",summary)
with (O/"complete_operator.csv").open("w",newline="") as f:
    writer=csv.DictWriter(f,fieldnames=["cores","case","lengths","default_ms","tuned_ms","amx_ms","default_to_tuned","tuned_to_amx","default_to_amx"])
    writer.writeheader()
    for x in cells:
        writer.writerow({"cores":x["cores"],"case":x["case"]["name"],"lengths":"+".join(map(str,x["case"]["lengths"])),**{k+"_ms":v for k,v in x["latency_ms"].items()},**{k:v["median"] for k,v in x["ratios"].items()}})
lines=["# Parameter-tuned GPU-flow baseline and AMX redesign","",
    "One frozen parameter-only configuration: "+key(selected["parameters"])+".",
    "151 distinct configurations were screened on two training geometries;14 shortlisted parameters were compared in three fresh processes before final confirmation.",
    "No stage, algorithm, or intermediate was removed from the GPU-flow baseline. AMX redesign is measured directly against this stronger baseline.","",
    "| Geometry | Default port ms | Tuned port ms | AMX redesign ms | Default / tuned | Tuned / AMX |","|---|---:|---:|---:|---:|---:|"]
for x in primary:
    v=x["latency_ms"];rat=x["ratios"]
    lines.append(f'| {x["case"]["name"]} {x["case"]["lengths"]} | {v["default"]:.3f} | {v["tuned"]:.3f} | {v["amx"]:.3f} | {rat["default_to_tuned"]["median"]:.3f}x | {rat["tuned_to_amx"]["median"]:.3f}x |')
lines+=["",f'Five-case geometric means: default/tuned {summary["GM"]["default_to_tuned"]:.3f}x; tuned/AMX {summary["GM"]["tuned_to_amx"]:.3f}x; default/AMX {summary["GM"]["default_to_amx"]:.3f}x.',
    "","Raw milliseconds are aggregated separately from same-process ratios; ratios need not equal quotients of displayed medians.",
    "","## Worker budgets","",
    "| Cores | Geometry | Default ms | Tuned ms | AMX ms | Tuned / AMX |","|---:|---|---:|---:|---:|---:|"]
for x in cells:
    if x["case"]["name"] not in ["M_B1","M_B4_ragged"]:continue
    v=x["latency_ms"];lines.append(f'| {x["cores"]} | {x["case"]["name"]} | {v["default"]:.3f} | {v["tuned"]:.3f} | {v["amx"]:.3f} | {x["ratios"]["tuned_to_amx"]["median"]:.3f}x |')
lines+=["","## Controls and provenance","",
    "The study has13 geometry/core cells and39 accepted process observations. Of42 attempted observations, the original96-core unequal-B4 three-process cohort was excluded in full after rep0 failed the frozen5% A/A rule. A new three-process cohort passed for all three arms; the original raw records remain preserved.",
    "All other ordinary fixes and CPU ISA support are shared. State reset and warmups lie outside clocks; fresh zeroed output allocation, normalization, exponentiation, coefficients, inverse/direct solve, matrix products, packing, readout and state update lie inside.",
    "The parameter-only source defaults match the frozen port bitwise.171 numerical/API checks,17 padding/source-copy checks, and8 real SGLang frontend checks pass. Padding0/16 preserves the computed output and state bitwise.",
    "The baseline's chunk64, state-tile64, output-tile128, dot-N64 and inverse scratch padding16 are fixed for every final geometry and core budget. Our existing AMX C32/variant13 is unchanged.",
    "The baseline retains the full inverse, U/Z, global coefficients/corrections/end-key tables, per-chunk incoming memory snapshots, independent state/readout grids and the original small-grid branching rule. Tuning changes their granularity, cache footprint and local address layout.",
    "Timing receipts cover Docker/image identity, source/binary hashes, physical-domain-balanced worker affinity, A/A ordering, and standby restoration. These are numerical-operator CPU comparisons; full-model inference and GPU-device comparisons have separate boundaries.",
    "The search establishes the strongest eligible measured configuration in the declared finite parameter envelope. It does not prove unrestricted optimality of every possible implementation of the GPU graph."]
(O/"REPORT.md").write_text("\n".join(lines)+"\n")
print(json.dumps({"complete":True,"GM":summary["GM"],"counts":summary["counts"],"largest_benchmark_normalized_rms":worst,"primary":[{k:v for k,v in x.items() if k!="processes"} for x in primary]},indent=2))
