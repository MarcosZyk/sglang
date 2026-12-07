"""Seven-metric audit for warmed KDA-core serving campaign, Docker only."""
from pathlib import Path
from collections import defaultdict
import argparse,datetime,hashlib,json,math,statistics
assert Path("/.dockerenv").exists()
ROOT=Path("/workspace")
parser=argparse.ArgumentParser();parser.add_argument("--out",required=True);args=parser.parse_args()
DEST=ROOT/"reports/kda_system/short_conv_support_20261127"/args.out
plan=json.loads((DEST/"plan.json").read_text())
status=json.loads((DEST/"status.json").read_text())
assert len(status["rows"])==plan["expected_cohorts"]
assert len(status["diagnostics"])==2*plan["independent_server_processes"]
assert status["complete"] and status["active"] is None and "error" not in status
assert plan["case_shape_warmup_output_tokens"]==8
assert len(status["warmups"])==plan["expected_case_shape_warmups"]+3*plan["independent_server_processes"]
NAMES=("prefill-kernel","prefill-KDA-layer","e2e-prefill","decode-kernel",
       "decode-KDA-layer","e2e-decode","e2e-total")
VARIANTS=("core_only",)
def gm(values):
 values=list(values);assert values and all(v>0 for v in values)
 return math.exp(statistics.mean(math.log(v) for v in values))
geometry=defaultdict(list)
for path in sorted(DEST.glob("geometry_r*.jsonl")):
 for line in path.read_text().splitlines():
  if line.strip():
   record=json.loads(line);geometry[record["measurement"]].append(record)
shape_warmups=[row for row in status["warmups"] if row["measurement"].startswith("shape_warmup_")]
expected_shape={(rep,case["case_id"],label)
                for rep in range(plan["independent_server_processes"])
                for case in plan["cases"] for label in plan["labels"]}
seen_shape=set()
for row in shape_warmups:
 key=(row["rep"],row["case"],row["label"])
 assert key in expected_shape and key not in seen_shape
 seen_shape.add(key)
 assert row["measurement"]==f"shape_warmup_{row['case']}_r{row['rep']}_{row['label']}"
 assert not row["profile_enabled"] and all(
     request["output_tokens"]==plan["case_shape_warmup_output_tokens"]
     for request in row["requests"])
 assert geometry[row["measurement"]]
assert seen_shape==expected_shape
def signature(record):
 return (record["mode"],record["tokens"],record["batch_size"],
         tuple(record.get("seq_lens_cpu",[])),
         tuple(record.get("extend_seq_lens_cpu",[])),
         tuple(record.get("extend_prefix_lens_cpu",[])),
         tuple(sorted(record["conv_input_layouts"].items())))
def selected_request_clock(requests):
 ranked=sorted(requests,key=lambda x:(x["e2e_ms"],x["request"]))
 n=len(ranked);return ranked[(n-1)//2:n//2+1]
def collect(row):
 records=geometry[row["measurement"]]
 assert records and all(x["mode"] in (1,2) for x in records)
 assert all(x["kda_calls"]==20 and x["layer1_calls"]==1 for x in records)
 for x in records:
  phase="prefill" if x["mode"]==1 else "decode"
  expected_conv="direct" if phase=="prefill" else "interleaved_v5"
  assert x["conv_dispatch"].get(f"{phase}_{expected_conv}",0)==20,(row["measurement"],x["conv_dispatch"])
  assert sum(x["conv_dispatch"].values())==20,(row["measurement"],x["conv_dispatch"])
 assert all(x["layer1_ns"]>=x["layer1_core_ns"]>0 for x in records)
 expected_core="optimized" if row["label"] in ("core_only","both") else "baseline"
 assert all(set(key.split(":")[0] for key in x["executed_cores"])=={expected_core} for x in records)
 selected=selected_request_clock(row["requests"])
 prefill=statistics.mean(x["ttft_ms"] for x in selected)
 decode=statistics.mean(x["e2e_ms"]-x["ttft_ms"] for x in selected)
 total=statistics.mean(x["e2e_ms"] for x in selected)
 assert abs(prefill+decode-total)<1e-7
 return dict(case=row["case"],rep=row["rep"],label=row["label"],
             measurement=row["measurement"],request_count=len(row["requests"]),
             selected_requests=[x["request"] for x in selected],
             geometry=[signature(x) for x in records],
             output_hashes={x["request"]:x["output_sha256"] for x in row["requests"]},
             metrics_ms={
               "prefill-kernel":sum(x["layer1_core_ns"] for x in records if x["mode"]==1)/1e6,
               "prefill-KDA-layer":sum(x["layer1_ns"] for x in records if x["mode"]==1)/1e6,
               "e2e-prefill":prefill,
               "decode-kernel":sum(x["layer1_core_ns"] for x in records if x["mode"]==2)/1e6,
               "decode-KDA-layer":sum(x["layer1_ns"] for x in records if x["mode"]==2)/1e6,
               "e2e-decode":decode,
               "e2e-total":total,
             },
             supplement_ms={
               "all_kda_prefill_core":sum(x["kda_core_ns"] for x in records if x["mode"]==1)/1e6,
               "all_kda_decode_core":sum(x["kda_core_ns"] for x in records if x["mode"]==2)/1e6,
               "cohort_elapsed":row["elapsed_ms"],
             })
arms=[collect(row) for row in status["rows"]]
cells=defaultdict(dict)
for arm in arms:
 key=(arm["case"],arm["rep"]);assert arm["label"] not in cells[key]
 cells[key][arm["label"]]=arm
assert len(cells)==len(plan["cases"])*plan["independent_server_processes"]
pairs=[];geometry_mismatches=[];baseline_geometry_mismatches=[];baseline_output_mismatches=[]
baseline_output_identical=0;baseline_output_total=0
output_matches={k:[0,0] for k in VARIANTS}
for (case,rep),group in sorted(cells.items()):
 assert set(group)==set(plan["labels"])
 A,B=group["reference_A"],group["reference_B"]
 assert A["output_hashes"].keys()==B["output_hashes"].keys()
 baseline_output_same=A["output_hashes"]==B["output_hashes"]
 baseline_same=sum(A["output_hashes"][request]==B["output_hashes"][request]
                   for request in A["output_hashes"])
 baseline_output_identical+=baseline_same
 baseline_output_total+=len(A["output_hashes"])
 if not baseline_output_same:
  baseline_output_mismatches.append(dict(case=case,rep=rep,
      requests=[request for request in A["output_hashes"]
                if A["output_hashes"][request]!=B["output_hashes"][request]]))
 baseline_geometry_match=A["geometry"]==B["geometry"]
 if not baseline_geometry_match:
  baseline_geometry_mismatches.append(dict(case=case,rep=rep,
                                           baseline_A=A["geometry"],baseline_B=B["geometry"]))
 base={name:statistics.mean([A["metrics_ms"][name],B["metrics_ms"][name]]) for name in NAMES}
 item=dict(case=case,rep=rep,baseline_ms=base,baseline_A_ms=A["metrics_ms"],
           baseline_B_ms=B["metrics_ms"],baseline_geometry_match=baseline_geometry_match,
           baseline_output_match=baseline_output_same,baseline_output_identical=baseline_same,
           arms={},output_match={},geometry_match={},valid_pair={})
 for variant in VARIANTS:
  v=group[variant]
  item["arms"][variant]={
      name:dict(optimized_ms=v["metrics_ms"][name],
                gain=base[name]/v["metrics_ms"][name]) for name in NAMES
  }
  item["geometry_match"][variant]=baseline_geometry_match and v["geometry"]==A["geometry"]
  item["valid_pair"][variant]=item["geometry_match"][variant] and baseline_output_same
  if not item["geometry_match"][variant]:
   geometry_mismatches.append(dict(case=case,rep=rep,variant=variant,
                                   baseline=A["geometry"],baseline_B=B["geometry"],
                                   candidate=v["geometry"]))
  common=A["output_hashes"].keys();n=sum(A["output_hashes"][x]==v["output_hashes"][x] for x in common)
  item["output_match"][variant]=dict(identical=n,total=len(common))
  output_matches[variant][0]+=n;output_matches[variant][1]+=len(common)
 pairs.append(item)
all_observed={variant:{name:gm(pair["arms"][variant][name]["gain"] for pair in pairs)
                       for name in NAMES} for variant in VARIANTS}
matched_pairs={variant:[p for p in pairs if p["valid_pair"][variant]]
               for variant in VARIANTS}
matched_counts={variant:len(matched_pairs[variant]) for variant in VARIANTS}
overall={variant:{name:gm(p["arms"][variant][name]["gain"] for p in matched_pairs[variant])
                  for name in NAMES} for variant in VARIANTS}
complete_cases={variant:[
 case["case_id"] for case in plan["cases"]
 if len([p for p in pairs if p["case"]==case["case_id"]])==plan["independent_server_processes"]
 and all(p["valid_pair"][variant] for p in pairs if p["case"]==case["case_id"])
] for variant in VARIANTS}
assert all(complete_cases[variant] for variant in VARIANTS)
complete_case_pairs={variant:[p for p in pairs if p["case"] in complete_cases[variant]]
                     for variant in VARIANTS}
complete_case_gm={variant:{
 name:gm(p["arms"][variant][name]["gain"] for p in complete_case_pairs[variant])
 for name in NAMES} for variant in VARIANTS}
aa_sensitivity={}
for variant in VARIANTS:
 aa_sensitivity[variant]={}
 for name in NAMES:
  primary=complete_case_pairs[variant]
  stable=[p for p in primary if
          2*abs(p["baseline_A_ms"][name]-p["baseline_B_ms"][name])/
          (p["baseline_A_ms"][name]+p["baseline_B_ms"][name])<=.05]
  aa_sensitivity[variant][name]=dict(
      threshold_pct=5,qualifying_cells=len(stable),total_cells=len(primary),
      paired_gm=gm(p["arms"][variant][name]["gain"] for p in stable) if stable else None)
def summarize_cases(geometry_matched):
 rows=[]
 for case in plan["cases"]:
  cid=case["case_id"];local=[p for p in pairs if p["case"]==cid]
  for variant in VARIANTS:
   selected=[p for p in local if p["valid_pair"][variant]] if geometry_matched else local
   if not selected:continue
   for name in NAMES:
    rows.append(dict(case=cid,batch=case["batch_size"],lengths=case["lengths"],
                     variant=variant,metric=name,processes=len(selected),
                     baseline_median_ms=statistics.median(p["baseline_ms"][name] for p in selected),
                     candidate_median_ms=statistics.median(p["arms"][variant][name]["optimized_ms"] for p in selected),
                     paired_gm=gm(p["arms"][variant][name]["gain"] for p in selected),
                     gain_min=min(p["arms"][variant][name]["gain"] for p in selected),
                     gain_max=max(p["arms"][variant][name]["gain"] for p in selected),
                     AA_diff_median_ms=statistics.median(abs(p["baseline_A_ms"][name]-p["baseline_B_ms"][name]) for p in selected),
                     AA_max_rel_pct=max(200*abs(p["baseline_A_ms"][name]-p["baseline_B_ms"][name])/
                                        (p["baseline_A_ms"][name]+p["baseline_B_ms"][name]) for p in selected)))
 return rows
case_rows=summarize_cases(True)
case_rows_all=summarize_cases(False)

profiles=defaultdict(list)
for path in sorted(DEST.glob("profile_r*.jsonl")):
 for line in path.read_text().splitlines():
  if line.strip():
   record=json.loads(line);profiles[record["measurement"]].append(record)
diag=[]
for row in status["diagnostics"]:
 record_set=profiles[row["measurement"]]
 geometry_set=geometry[row["measurement"]]
 assert record_set and geometry_set and len(record_set)==len(geometry_set)
 assert all(r["layer1_conv_prefill_ns"]>0 for r in record_set if r["mode"]==1)
 assert all(r["layer1_conv_decode_ns"]>0 for r in record_set if r["mode"]==2)
 item=dict(case=row["case"],rep=row["rep"],label=row["label"])
 for phase,mode in (("prefill",1),("decode",2)):
  item[f"{phase}_layer1_conv_ms"]=sum(r.get(f"layer1_conv_{phase}_ns",0) for r in record_set if r["mode"]==mode)/1e6
  item[f"{phase}_layer1_core_ms"]=sum(r["layer1_core_ns"] for r in geometry_set if r["mode"]==mode)/1e6
  item[f"{phase}_layer1_ms"]=sum(r["layer1_ns"] for r in geometry_set if r["mode"]==mode)/1e6
  assert item[f"{phase}_layer1_ms"]>item[f"{phase}_layer1_conv_ms"]>0
  assert item[f"{phase}_layer1_ms"]>item[f"{phase}_layer1_core_ms"]>0
 diag.append(item)
cost_model=[]
for rep in range(plan["independent_server_processes"]):
 a=next((x for x in diag if x["rep"]==rep and x["label"]=="reference_A"),None)
 o=next((x for x in diag if x["rep"]==rep and x["label"]=="core_only"),None)
 if a and o:
  main_pair=next(p for p in pairs if p["case"]=="M_B4_equal" and p["rep"]==rep)
  for phase,metric in (("prefill","prefill-KDA-layer"),("decode","decode-KDA-layer")):
   baseline_layer=a[f"{phase}_layer1_ms"]
   baseline_core=a[f"{phase}_layer1_core_ms"]
   optimized_core=o[f"{phase}_layer1_core_ms"]
   cost_model.append(dict(
       rep=rep,phase=phase,
       baseline_conv_fraction=a[f"{phase}_layer1_conv_ms"]/baseline_layer,
       baseline_core_fraction=baseline_core/baseline_layer,
       core_ratio=baseline_core/optimized_core,
       amdahl_layer_gain=baseline_layer/(baseline_layer-baseline_core+optimized_core),
       profiled_layer_gain=baseline_layer/o[f"{phase}_layer1_ms"],
       unprofiled_paired_layer_gain=main_pair["arms"]["core_only"][metric]["gain"],
       geometry_match=main_pair["geometry_match"]["core_only"],
       valid_pair=main_pair["valid_pair"]["core_only"]))
result=dict(complete=True,utc=datetime.datetime.now(datetime.timezone.utc).isoformat(),
            campaign_status_complete=status["complete"],campaign_terminal_error=status.get("error"),
            campaign_validation=status["validation"],
            analysis_source_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
            campaign_manifest_sha256=hashlib.sha256((DEST/"manifest.json").read_bytes()).hexdigest(),
            metric_order=NAMES,source_dir=str(DEST.relative_to(ROOT)),
            model_revision=plan["model_revision"],cases=[x["case_id"] for x in plan["cases"]],
            processes=plan["independent_server_processes"],cohorts=len(arms),
            overall_paired_gm=overall,all_observed_paired_gm=all_observed,
            matched_counts=matched_counts,complete_cases=complete_cases,
            complete_case_paired_gm=complete_case_gm,
            aa_sensitivity=aa_sensitivity,
            shape_warmups=dict(count=len(shape_warmups),output_tokens=plan["case_shape_warmup_output_tokens"]),
            case_rows=case_rows,case_rows_all=case_rows_all,
            pairs=pairs,arms=arms,
            geometry_mismatches=geometry_mismatches,
            baseline_geometry_mismatches=baseline_geometry_mismatches,
            baseline_output_mismatches=baseline_output_mismatches,
            baseline_output_matches=dict(identical=baseline_output_identical,total=baseline_output_total),
            output_matches=output_matches,
            diagnostic=diag,cost_model=cost_model)
(DEST/"seven_metrics.json").write_text(json.dumps(result,indent=2)+"\n")
lines=["# A3B KDA core with common optimized short convolution","",
       "The tuned GPU-flow CPU port and final AMX core use the same direct prefill and fused AVX-512 decode convolution. Timed workloads are unchanged from the frozen six-case plan; each arm receives an eight-token same-shape warmup before each timed case. Each process compares the reference A/B mean with the candidate after actual-geometry and baseline A/B output checks. Instrumented diagnostic clocks are excluded.","",
       f'|Metric|Core gain on {len(complete_cases["core_only"])}/{len(plan["cases"])} complete cases ({len(complete_case_pairs["core_only"])}/{len(pairs)} cells)|',
       "|---|---:|"]
for name in NAMES:
 lines.append(f'|{name}|{complete_case_gm["core_only"][name]:.4f}×|')
if len(complete_cases["core_only"])<len(plan["cases"]):
 lines+=["","No complete six-case matrix GM is reported. The table is a balanced complete-case subset; excluded cases remain in the per-case and as-served reports.",
         "","## All validated cells (descriptive pooled GM)","",
         f'|Metric|Core gain ({matched_counts["core_only"]}/{len(pairs)} cells)|',
         "|---|---:|"]
 for name in NAMES:
  lines.append(f'|{name}|{overall["core_only"][name]:.4f}×|')
lines+=["","## A/A 5% sensitivity screen","",
        "This post-analysis, per-metric screen is descriptive and can weight cases unequally; it does not replace the primary complete-case matrix.","",
        "|Metric|Primary GM|A/A ≤5% GM|Qualifying cells|",
        "|---|---:|---:|---:|"]
for name in NAMES:
 row=aa_sensitivity["core_only"][name]
 value=f'{row["paired_gm"]:.4f}×' if row["paired_gm"] is not None else "N/A"
 lines.append(f'|{name}|{complete_case_gm["core_only"][name]:.4f}×|{value}|{row["qualifying_cells"]}/{row["total_cells"]}|')
lines+=["","## As-served E2E with scheduling effects","",
        "|Metric|Core gain, all cells|","|---|---:|"]
for name in ("e2e-prefill","e2e-decode","e2e-total"):
 lines.append(f'|{name}|{all_observed["core_only"][name]:.4f}×|')
lines+=["","## Per-case seven metrics","",
        "|Case|Metric|N processes|Baseline ms|Candidate ms|Paired GM|Process range|A/A median Δ ms|A/A max Δ %|",
        "|---|---|---:|---:|---:|---:|---:|---:|---:|"]
for case in plan["cases"]:
 cid=case["case_id"]
 for name in NAMES:
  row=next((r for r in case_rows if r["case"]==cid and r["variant"]=="core_only" and r["metric"]==name),None)
  if row is None:lines.append(f'|{cid}|{name}|0|N/A|N/A|N/A|N/A|N/A|N/A|')
  else:lines.append(f'|{cid}|{name}|{row["processes"]}|{row["baseline_median_ms"]:.2f}|{row["candidate_median_ms"]:.2f}|{row["paired_gm"]:.3f}×|{row["gain_min"]:.3f}–{row["gain_max"]:.3f}×|{row["AA_diff_median_ms"]:.2f}|{row["AA_max_rel_pct"]:.1f}%|')
lines+=["","## Per-case as-served E2E, all scheduled cohorts","",
        "These ratios include every model load and any changed forward scheduling; they are descriptive request-level observations.","",
        "|Case|Metric|N processes|Baseline ms|Candidate ms|Paired GM|Process range|A/A max Δ %|",
        "|---|---|---:|---:|---:|---:|---:|---:|"]
for case in plan["cases"]:
 cid=case["case_id"]
 for name in ("e2e-prefill","e2e-decode","e2e-total"):
  row=next(r for r in case_rows_all if r["case"]==cid and r["variant"]=="core_only" and r["metric"]==name)
  lines.append(f'|{cid}|{name}|{row["processes"]}|{row["baseline_median_ms"]:.2f}|{row["candidate_median_ms"]:.2f}|{row["paired_gm"]:.3f}×|{row["gain_min"]:.3f}–{row["gain_max"]:.3f}×|{row["AA_max_rel_pct"]:.1f}%|')
lines+=["","## Attribution controls","",
        f'Actual forward geometry differs within baseline A/B in {len(baseline_geometry_mismatches)} case/process cells.',
        f'Actual forward geometry fails the A/B/candidate match in {len(geometry_mismatches)} case/process cells out of {len(pairs)}.',
        f'Baseline A/B output IDs agree in {baseline_output_identical}/{baseline_output_total} requests; {len(baseline_output_mismatches)} case/process cells fail the A/B output control.',
        f'Campaign terminal validation: complete={status["complete"]}; error={status.get("error")}.',
        "Dispatch audit: both core arms execute direct prefill and interleaved-v5 decode once in each of 20 KDA layers per forward; no silent reference fallback."]
for variant,(same,total) in output_matches.items():
 lines.append(f'- {variant}: {same}/{total} output token sequences exactly match reference A.')
if diag:
 lines+=["","## Separate B4 stage diagnosis","",
         "These instrumented clocks are excluded from the seven main gains. The layer estimate substitutes only measured core time, keeping other stages fixed.","",
         "|Rep|Phase|Conv share|Core share|Core ratio|Amdahl layer estimate|Profiled layer ratio|Unprofiled paired layer ratio|",
         "|---:|---|---:|---:|---:|---:|---:|---:|"]
 for row in cost_model:
  lines.append(f'|{row["rep"]}|{row["phase"]}|{row["baseline_conv_fraction"]*100:.1f}%|{row["baseline_core_fraction"]*100:.1f}%|{row["core_ratio"]:.3f}×|{row["amdahl_layer_gain"]:.3f}×|{row["profiled_layer_gain"]:.3f}×|{row["unprofiled_paired_layer_gain"]:.3f}×|')
lines+=["","Batch kernel/layer clocks are cumulative across each offered cohort; E2E is the median request. Output or execution-geometry changes limit causal attribution of E2E differences."]
(DEST/"SUMMARY.md").write_text("\n".join(lines)+"\n")
print(json.dumps(dict(complete_case_paired_gm=complete_case_gm,complete_cases=complete_cases,
 aa_sensitivity=aa_sensitivity,
 matched_pooled_paired_gm=overall,matched_counts=matched_counts,
 as_served_e2e_gm={m:all_observed["core_only"][m] for m in ("e2e-prefill","e2e-decode","e2e-total")},
 geometry_mismatches=len(geometry_mismatches),baseline_geometry_mismatches=len(baseline_geometry_mismatches),
 baseline_output_matches=dict(identical=baseline_output_identical,total=baseline_output_total),
 baseline_output_mismatches=baseline_output_mismatches,
 output_matches=output_matches,diagnostic=diag,cost_model=cost_model),indent=2))
