"""Select one global tuned flow on training data; aggregate held-out pairs."""
from padded_common import *
import csv
a=argparse.ArgumentParser();a.add_argument("stage",choices=["screen","shortlist","confirm"]);args=a.parse_args()
P=O/args.stage;plan=json.loads((P/"plan.json").read_text())
assert json.loads((P/"ENVIRONMENT_RESTORED.json").read_text())["complete"]
for name,h in plan["hashes"].items():assert sha(R/name)==h,name
records=[]
for config in plan["configs"]:
    p=P/f'worker_c{config["cores"]}_r{config["rep"]}.json'
    x=json.loads(p.read_text());assert x["complete"] and x["plan_sha256"]==sha(P/"plan.json")
    records.append((config,x))
gm=lambda xs:math.exp(statistics.mean(math.log(v) for v in xs))
if args.stage=="screen":
    by_parameter={}
    for config,x in records:
        for row in x["rows"]:by_parameter.setdefault(row["parameter_id"],[]).append(row)
    assert len(by_parameter)==144
    ranking=[]
    for pid,rows in by_parameter.items():
        assert len(rows)==2
        ranking.append({"id":pid,"parameters":rows[0]["parameters"],
                        "score":gm(row["default_to_tuned"] for row in rows),
                        "all_AA_pass":all(row["all_AA_pass"] for row in rows),
                        "case_ratios":{row["case"]["name"]:row["default_to_tuned"] for row in rows}})
    ranking.sort(key=lambda x:x["score"],reverse=True)
    good=[x for x in ranking if x["all_AA_pass"]]
    assert len(good)>=6
    selected=good[:6]
    default=next(x for x in ranking if x["parameters"]==DEFAULT)
    if not any(x["parameters"]==DEFAULT for x in selected):
        selected=selected[:5]+[default]
    write(O/"SCREEN_SUMMARY.json",{"complete":True,"ranking":ranking,"coarse_only":True,"utc":utc()})
    write(O/"SHORTLIST.json",{"complete":True,"parameters":[x["parameters"] for x in selected],
                            "selected_rows":selected,"screen_sha256":sha(P/"worker_c64_r0.json"),
                            "policy":"Top five/toplevel six paired global training scores plus unchanged defaults; three-process confirmation selects the final fixed configuration",
                            "utc":utc()})
    print("SHORTLIST",json.dumps(selected,indent=2),flush=True)
elif args.stage=="shortlist":
    by_parameter={}
    for config,x in records:
        for row in x["rows"]:
            by_parameter.setdefault(row["parameter_id"],{}).setdefault(row["case"]["name"],[]).append({"rep":config["rep"],"row":row})
    ranking=[]
    for pid,cases in by_parameter.items():
        assert set(cases)=={"M_B1","L_B1"}
        for rows in cases.values():assert sorted(x["rep"] for x in rows)==[0,1,2]
        ratios={name:statistics.median(x["row"]["default_to_tuned"] for x in rows) for name,rows in cases.items()}
        valid=all(x["row"]["all_AA_pass"] for rows in cases.values() for x in rows)
        p=next(iter(cases.values()))[0]["row"]["parameters"]
        ranking.append({"id":pid,"parameters":p,"score":gm(ratios.values()),"case_ratios":ratios,"all_AA_pass":valid})
    ranking.sort(key=lambda x:x["score"],reverse=True)
    valid=[x for x in ranking if x["all_AA_pass"]]
    assert valid,"No wholly accepted parameter cohort; repeat entire candidate cohorts"
    selected=valid[0]
    write(O/"SHORTLIST_CONFIRMATION.json",{"complete":True,"ranking":ranking,"utc":utc()})
    evidence={str((P/"plan.json").relative_to(R)):sha(P/"plan.json"),
              str((P/"ENVIRONMENT_RESTORED.json").relative_to(R)):sha(P/"ENVIRONMENT_RESTORED.json")}
    evidence.update({str(p.relative_to(R)):sha(p) for p in P.glob("worker_*.json")})
    write(O/"SELECTED_PARAMETERS.json",{"complete":True,"frozen_before_final_confirmation":True,
          "parameters":selected["parameters"],"training_score":selected["score"],"training_cases":["M_B1","L_B1"],
          "held_out_cases":["S_B1","M_B4_equal","M_B4_ragged"],"held_out_core_budgets":[32,48,80,96],
          "source_grid_size":144,"shortlist_size":len(ranking),"padding_extension_configs":plan["padding_extension_configs"],"total_distinct_searched_configs":plan["total_distinct_searched_configs"],"selection":"One global maximum geometric-mean paired score among wholly accepted three-process shortlist cohorts",
          "unchanged_flow":True,"source_derivation_sha256":sha(O/"SOURCE_DERIVATION.json"),"padding_derivation_sha256":sha(O/"PADDING_DERIVATION.json"),
          "binary_sha256":sha(R/json.loads((O/"BUILD_PADDED.json").read_text())["binary"]),
          "evidence_hashes":evidence,"utc":utc()})
    print("FROZEN SELECTED PARAMETERS",json.dumps(selected,indent=2),flush=True)
else:
    by_cell={}
    for config,x in records:
        for row in x["rows"]:
            cell=(config["cores"],row["case"]["name"])
            by_cell.setdefault(cell,[]).append({"rep":config["rep"],"row":row})
    cells=[];failures=[]
    for (cores,name),rows in sorted(by_cell.items()):
        assert sorted(x["rep"] for x in rows)==[0,1,2]
        valid=all(x["row"]["all_AA_pass"] for x in rows)
        if not valid:failures.append({"cores":cores,"case":name,"failed_reps":[x["rep"] for x in rows if not x["row"]["all_AA_pass"]]})
        latency={prefix:statistics.median(pair_median(x["row"],prefix) for x in rows) for prefix in ["default","tuned","amx"]}
        ratios={}
        for ratio in ["default_to_tuned","tuned_to_amx","default_to_amx"]:
            vals=[x["row"][ratio] for x in rows]
            ratios[ratio]={"median":statistics.median(vals),"min":min(vals),"max":max(vals),"per_process":vals}
        cells.append({"cores":cores,"case":rows[0]["row"]["case"],"latency_ms":latency,"ratios":ratios,"all_AA_pass":valid,"processes":rows})
    primary=[next(x for x in cells if x["cores"]==64 and x["case"]["name"]==case["name"]) for case in CASES]
    summary={"complete":not failures,"utc":utc(),"cells":cells,"primary":primary,"failures":failures,
             "GM":{ratio:gm(x["ratios"][ratio]["median"] for x in primary) for ratio in ["default_to_tuned","tuned_to_amx","default_to_amx"]},
             "selected":json.loads((O/"SELECTED_PARAMETERS.json").read_text()),
             "aggregation":"Median process latency separately from median of same-process ratios; GM over five prespecified primary cases; all three process A/A gates required",
             "scope":"Complete fresh-state KDA operator, trained A3B operands with ServeGen sequence geometries; parameter-only GPU-flow tuning keeps all stages/materializations",
             "evidence_hashes":{str(p.relative_to(R)):sha(p) for p in [P/"plan.json",P/"ENVIRONMENT_RESTORED.json",O/"SELECTED_PARAMETERS.json"]+sorted(P.glob("worker_*.json"))}}
    write(O/"AGGREGATE.json",summary)
    if failures:
        print("REPEAT ENTIRE REJECTED CELL COHORTS",json.dumps(failures,indent=2));raise SystemExit(3)
    with (O/"complete_operator.csv").open("w",newline="") as f:
        writer=csv.DictWriter(f,fieldnames=["cores","case","lengths","default_ms","tuned_ms","amx_ms","default_to_tuned","tuned_to_amx","default_to_amx"])
        writer.writeheader()
        for x in cells:
            writer.writerow({"cores":x["cores"],"case":x["case"]["name"],"lengths":"+".join(map(str,x["case"]["lengths"])),
                             **{k+"_ms":v for k,v in x["latency_ms"].items()},
                             **{k:v["median"] for k,v in x["ratios"].items()}})
    lines=["# Parameter-tuned GPU-flow baseline and AMX redesign","",
           "One frozen global parameter configuration: "+key(summary["selected"]["parameters"])+".",
           "All five primary cases run at64 balanced cores; each has three accepted fresh-process observations.",
           "The GPU pipeline retains inverse/transformed tables, incoming-memory snapshots, stage dispatches and generic pack/GEMM. Only local block sizes change.","",
           "| Geometry | Default GPU port ms | Parameter-tuned port ms | AMX redesigned ms | Default / tuned | Tuned / AMX |",
           "|---|---:|---:|---:|---:|---:|"]
    for x in primary:
        v=x["latency_ms"];rat=x["ratios"]
        lines.append(f'| {x["case"]["name"]} {x["case"]["lengths"]} | {v["default"]:.3f} | {v["tuned"]:.3f} | {v["amx"]:.3f} | {rat["default_to_tuned"]["median"]:.3f}x | {rat["tuned_to_amx"]["median"]:.3f}x |')
    lines+=["",f'Geometric means: default/tuned {summary["GM"]["default_to_tuned"]:.3f}x; tuned/AMX {summary["GM"]["tuned_to_amx"]:.3f}x; default/AMX {summary["GM"]["default_to_amx"]:.3f}x.',
            "","The tuning search tests144 discrete configurations on two training geometries, then confirms a padding-refined shortlist in three fresh processes before holding out the short singleton, both B4 cases and the remaining core budgets.",
            "Ordinary execution support, state resets, fresh output initialization, precision and standard CPU ISA support are shared. Numerical/parameter validation and the source-only diff accompany this campaign.",
            "These measurements characterize the declared parameter search envelope, not a proof of an unrestricted optimal GPU-flow implementation."]
    (O/"REPORT.md").write_text("\n".join(lines)+"\n")
    print(json.dumps({"GM":summary["GM"],"primary":[{k:v for k,v in x.items() if k!="processes"} for x in primary]},indent=2))
