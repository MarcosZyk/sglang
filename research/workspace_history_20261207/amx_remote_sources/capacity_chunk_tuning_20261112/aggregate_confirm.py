"""Aggregate complete cohorts and request fresh full-cohort repeats for failed A/A."""
from capacity_common import *
a=argparse.ArgumentParser();a.add_argument("--round",type=int,required=True);a.add_argument("--stages",nargs="+",required=True);args=a.parse_args()
target=O/f"AGGREGATE_round{args.round:02d}.json";assert not target.exists()
selection=json.loads((O/"CONFIRM_SELECTION.json").read_text())
expected={(c["name"],v["id"]):(c,v) for c in selection["cases"] for v in c["variants"]}
accepted={};latest={};files=[]
for stage in args.stages:
    P=O/stage;plan=json.loads((P/"plan.json").read_text());assert json.loads((P/"ENVIRONMENT_RESTORED.json").read_text())["complete"]
    for f,h in plan["hashes"].items():assert sha(R/f)==h,f
    records=[(f,json.loads(f.read_text())) for f in sorted(P.glob("worker_*.json"))]
    assert len(records)==len(plan["configs"]) and all(w["complete"] for f,w in records)
    files += [P/"plan.json",P/"ENVIRONMENT_RESTORED.json",*(f for f,w in records)]
    cohorts={}
    for f,w in records:
        for row in w["rows"]:
            k=(row["case"]["name"],row["candidate"]["id"])
            assert k in expected
            cohorts.setdefault(k,[]).append({"rep":w["rep"],"source":str(f.relative_to(R)),"row":row})
    for k,cohort in cohorts.items():
        assert len(cohort)==3 and sorted(c["rep"] for c in cohort)==[0,1,2],(k,cohort)
        failure=[{"rep":c["rep"],"AA":{n:g for n,g in c["row"]["AA"].items() if not g["pass"]}} for c in cohort if not c["row"]["all_AA_pass"]]
        latest[k]={"stage":stage,"cohort":cohort,"failures":failure}
        if failure:accepted.pop(k,None)
        else:accepted[k]=latest[k]
results=[]
for k,v in accepted.items():
    rows=[c["row"] for c in v["cohort"]];latencies={arm:[pair_median(row,arm) for row in rows] for arm in ["anchor","capacity","amx"]}
    ratios={name:[row[name] for row in rows] for name in ["anchor_to_capacity","capacity_to_amx","anchor_to_amx"]}
    results.append({"case":rows[0]["case"],"candidate":rows[0]["candidate"],"accepted_stage":v["stage"],"raw_sources":[c["source"] for c in v["cohort"]],
                    "latency_ms":{arm:{"median":statistics.median(x),"min":min(x),"max":max(x),"process_values":x} for arm,x in latencies.items()},
                    "ratios":{name:{"median":statistics.median(x),"geomean":math.exp(statistics.mean(math.log(y) for y in x)),"min":min(x),"max":max(x),"process_values":x} for name,x in ratios.items()},
                    "maximum_AA_deviation":max(g["deviation"] for row in rows for g in row["AA"].values()),
                    "maximum_validation_rms":max(e[s]["normalized_rms"] for row in rows for e in row["validation"].values() for s in ["output","state"])})
failures=[{"case":expected[k][0]["name"],"cores":expected[k][0]["cores"],"candidate_id":k[1],"last_stage":latest.get(k,{}).get("stage"),
           "failed_reps":latest.get(k,{}).get("failures",[])} for k in expected if k not in accepted]
record={"complete":not failures,"utc":utc(),"round":args.round,"stages":args.stages,"expected_cohorts":len(expected),"accepted_cohorts":len(accepted),
        "accepted_observations":3*len(accepted),"results":results,"failures":failures,
        "aggregation":"Latency median of three A/A pair-medians; ratios summarized from direct same-process ratios. Complete three-process cohorts only.",
        "hashes":{str(f.relative_to(R)):sha(f) for f in [S/"aggregate_confirm.py",O/"CONFIRM_SELECTION.json",*files]}}
write(target,record)
if failures:
    stage=f"confirm_repeat{args.round:02d}";P=O/(stage+"_REQUEST.json");assert not P.exists()
    selected=[]
    for c in selection["cases"]:
        variants=[v for v in c["variants"] if (c["name"],v["id"]) not in accepted]
        if variants:selected.append({**c,"variants":variants})
    write(P,{"complete":True,"stage":stage,"cases":selected,"reason":"At least one A/A replica failed. Replace the full three-process cohort for each failed geometry/parameter, including all three implementations. Identical source, operands, parameters, reset and clocks.",
             "aggregate_path":str(target.relative_to(R)),"aggregate_sha256":sha(target),"previous_stages":args.stages,"original_plan_sha256":sha(O/"confirm/plan.json")})
    print("REPEAT REQUEST",stage,len(failures),"cohorts",failures,flush=True)
print("AGGREGATED",record["complete"],len(accepted),"accepted",len(failures),"failed",flush=True)
for r in results:print(r["case"]["name"],r["candidate"]["id"],{k:round(x["median"],5) for k,x in r["latency_ms"].items()},
                      {k:round(x["median"],6) for k,x in r["ratios"].items()},flush=True)
