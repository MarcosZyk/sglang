"""Seven-metric and geometry audit for A3B convolution factorial, Docker only."""
from pathlib import Path
from collections import defaultdict
import argparse,datetime,hashlib,json,math,statistics
assert Path("/.dockerenv").exists()
ROOT=Path("/workspace")
parser=argparse.ArgumentParser();parser.add_argument("--out",required=True);args=parser.parse_args()
DEST=ROOT/"reports/kda_system/short_conv_20261127"/args.out
plan=json.loads((DEST/"plan.json").read_text())
status=json.loads((DEST/"status.json").read_text())
assert status["complete"] and len(status["rows"])==plan["expected_cohorts"]
NAMES=("prefill-kernel","prefill-KDA-layer","e2e-prefill","decode-kernel",
       "decode-KDA-layer","e2e-decode","e2e-total")
VARIANTS=("core_only","conv_only","both")
def gm(values):
 values=list(values);assert values and all(v>0 for v in values)
 return math.exp(statistics.mean(math.log(v) for v in values))
geometry=defaultdict(list)
for path in sorted(DEST.glob("geometry_r*.jsonl")):
 for line in path.read_text().splitlines():
  if line.strip():
   record=json.loads(line);geometry[record["measurement"]].append(record)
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
 expected_conv="direct" if row["label"] in ("conv_only","both") else "reference"
 for x in records:
  phase="prefill" if x["mode"]==1 else "decode"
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
pairs=[];geometry_mismatches=[];baseline_geometry_mismatches=[];output_matches={k:[0,0] for k in VARIANTS}
for (case,rep),group in sorted(cells.items()):
 assert set(group)==set(plan["labels"])
 A,B=group["reference_A"],group["reference_B"]
 assert A["output_hashes"]==B["output_hashes"]
 baseline_geometry_match=A["geometry"]==B["geometry"]
 if not baseline_geometry_match:
  baseline_geometry_mismatches.append(dict(case=case,rep=rep,
                                           baseline_A=A["geometry"],baseline_B=B["geometry"]))
 base={name:statistics.mean([A["metrics_ms"][name],B["metrics_ms"][name]]) for name in NAMES}
 item=dict(case=case,rep=rep,baseline_ms=base,baseline_A_ms=A["metrics_ms"],
           baseline_B_ms=B["metrics_ms"],baseline_geometry_match=baseline_geometry_match,
           arms={},output_match={},geometry_match={})
 for variant in VARIANTS:
  v=group[variant]
  item["arms"][variant]={
      name:dict(optimized_ms=v["metrics_ms"][name],
                gain=base[name]/v["metrics_ms"][name]) for name in NAMES
  }
  item["geometry_match"][variant]=baseline_geometry_match and v["geometry"]==A["geometry"]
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
matched_pairs={variant:[p for p in pairs if p["geometry_match"][variant]]
               for variant in VARIANTS}
matched_counts={variant:len(matched_pairs[variant]) for variant in VARIANTS}
overall={variant:{name:gm(p["arms"][variant][name]["gain"] for p in matched_pairs[variant])
                  for name in NAMES} for variant in VARIANTS}
def summarize_cases(geometry_matched):
 rows=[]
 for case in plan["cases"]:
  cid=case["case_id"];local=[p for p in pairs if p["case"]==cid]
  for variant in VARIANTS:
   selected=[p for p in local if p["geometry_match"][variant]] if geometry_matched else local
   if not selected:continue
   for name in NAMES:
    rows.append(dict(case=cid,batch=case["batch_size"],lengths=case["lengths"],
                     variant=variant,metric=name,processes=len(selected),
                     baseline_median_ms=statistics.median(p["baseline_ms"][name] for p in selected),
                     candidate_median_ms=statistics.median(p["arms"][variant][name]["optimized_ms"] for p in selected),
                     paired_gm=gm(p["arms"][variant][name]["gain"] for p in selected),
                     gain_min=min(p["arms"][variant][name]["gain"] for p in selected),
                     gain_max=max(p["arms"][variant][name]["gain"] for p in selected),
                     AA_diff_median_ms=statistics.median(abs(p["baseline_A_ms"][name]-p["baseline_B_ms"][name]) for p in selected)))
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
 records=profiles[row["measurement"]]
 assert records and all(r["layer1_conv_prefill_ns"]>0 for r in records if r["mode"]==1)
 diag.append(dict(case=row["case"],rep=row["rep"],label=row["label"],
                  prefill_layer1_conv_ms=sum(r.get("layer1_conv_prefill_ns",0) for r in records if r["mode"]==1)/1e6,
                  prefill_layer1_ms=sum(r["layer1_ns"] for r in records if r["mode"]==1)/1e6,
                  decode_layer1_conv_ms=sum(r.get("layer1_conv_decode_ns",0) for r in records if r["mode"]==2)/1e6))
cost_model=[]
for rep in range(plan["independent_server_processes"]):
 a=next((x for x in diag if x["rep"]==rep and x["label"]=="reference_A"),None)
 o=next((x for x in diag if x["rep"]==rep and x["label"]=="conv_only"),None)
 if a and o:
  base_layer=a["prefill_layer1_ms"];base_conv=a["prefill_layer1_conv_ms"]
  direct_conv=o["prefill_layer1_conv_ms"]
  assert base_layer>base_conv>0 and direct_conv>0
  main_pair=next(p for p in pairs if p["case"]=="M_B4_equal" and p["rep"]==rep)
  cost_model.append(dict(rep=rep,baseline_conv_fraction=base_conv/base_layer,
                         amdahl_layer_gain=base_layer/(base_layer-base_conv+direct_conv),
                         profiled_layer_gain=base_layer/o["prefill_layer1_ms"],
                         unprofiled_paired_layer_gain=main_pair["arms"]["conv_only"]["prefill-KDA-layer"]["gain"],
                         geometry_match=main_pair["geometry_match"]["conv_only"]))
result=dict(complete=True,utc=datetime.datetime.now(datetime.timezone.utc).isoformat(),
            analysis_source_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
            campaign_manifest_sha256=hashlib.sha256((DEST/"manifest.json").read_bytes()).hexdigest(),
            metric_order=NAMES,source_dir=str(DEST.relative_to(ROOT)),
            model_revision=plan["model_revision"],cases=[x["case_id"] for x in plan["cases"]],
            processes=plan["independent_server_processes"],cohorts=len(arms),
            overall_paired_gm=overall,all_observed_paired_gm=all_observed,
            matched_counts=matched_counts,case_rows=case_rows,case_rows_all=case_rows_all,
            pairs=pairs,arms=arms,
            geometry_mismatches=geometry_mismatches,
            baseline_geometry_mismatches=baseline_geometry_mismatches,
            output_matches=output_matches,
            diagnostic=diag,cost_model=cost_model)
(DEST/"seven_metrics.json").write_text(json.dumps(result,indent=2)+"\n")
lines=["# A3B KDA core × short convolution factorial","","Seven primary metrics use the frozen selected layer1 and median-request boundaries. Values are baseline A/B mean divided by each candidate within one model load, then geometric mean across geometry-matched cells. The diagnostic conv timers are excluded from these gains.","",
       f'|Metric|Core only ({matched_counts["core_only"]}/{len(pairs)})|Conv only ({matched_counts["conv_only"]}/{len(pairs)})|Both ({matched_counts["both"]}/{len(pairs)})|',
       "|---|---:|---:|---:|"]
for name in NAMES:
 lines.append("|"+name+"|"+"|".join(f'{overall[v][name]:.4f}×' for v in VARIANTS)+"|")
if any(n<len(pairs) for n in matched_counts.values()):
 lines+=["","This is a geometry-matched subset; a variant with fewer than 18 cells has no complete-matrix gain estimate. The excluded cells remain in the raw report."]
lines+=["","## As-served E2E with scheduling effects","",
        "|Metric|Core only|Conv only|Both|","|---|---:|---:|---:|"]
for name in ("e2e-prefill","e2e-decode","e2e-total"):
 lines.append("|"+name+"|"+"|".join(f'{all_observed[v][name]:.4f}×' for v in VARIANTS)+"|")
lines+=["","## Per-case seven metrics","",
        "|Case|Variant|Metric|N processes|Baseline ms|Candidate ms|Paired GM|Process range|A/A median Δ ms|",
        "|---|---|---|---:|---:|---:|---:|---:|---:|"]
for case in plan["cases"]:
 cid=case["case_id"]
 for variant in VARIANTS:
  for name in NAMES:
   row=next((r for r in case_rows if r["case"]==cid and r["variant"]==variant and r["metric"]==name),None)
   if row is None:lines.append(f'|{cid}|{variant}|{name}|0|N/A|N/A|N/A|N/A|N/A|')
   else:lines.append(f'|{cid}|{variant}|{name}|{row["processes"]}|{row["baseline_median_ms"]:.2f}|{row["candidate_median_ms"]:.2f}|{row["paired_gm"]:.3f}×|{row["gain_min"]:.3f}–{row["gain_max"]:.3f}×|{row["AA_diff_median_ms"]:.2f}|')
lines+=["","## Attribution controls","",
        f'Actual forward geometry differs within baseline A/B in {len(baseline_geometry_mismatches)} case/process cells.',
        f'Actual forward geometry fails the A/B/candidate match in {len(geometry_mismatches)} case/process/variant cells out of {len(pairs)*len(VARIANTS)}.',
        'Dispatch audit: every selected direct arm executes the direct short convolution once in each of 20 KDA layers per forward; no silent reference fallback.']
for variant,(same,total) in output_matches.items():
 lines.append(f'- {variant}: {same}/{total} output token sequences exactly match baseline.')
if diag:
 lines+=["","Separate stage-profile diagnosis; these clocks include instrumentation and are excluded from the seven main gains.","",
         "|Rep|Phase|Reference layer1 conv ms|Direct layer1 conv ms|Conv ratio|",
         "|---:|---|---:|---:|---:|"]
 for rep in range(plan["independent_server_processes"]):
  a=next((x for x in diag if x["rep"]==rep and x["label"]=="reference_A"),None)
  o=next((x for x in diag if x["rep"]==rep and x["label"]=="conv_only"),None)
  if a and o:
   for phase in ("prefill","decode"):
    key=f"{phase}_layer1_conv_ms"
    lines.append(f'|{rep}|{phase}|{a[key]:.2f}|{o[key]:.2f}|{a[key]/o[key]:.3f}×|')
if cost_model:
 lines+=["","B4 prefill cost-model check. The profile-based prediction substitutes only convolution time; the final column is the separate unprofiled main campaign.","",
         "|Rep|Baseline conv share|Amdahl estimate|Profiled layer ratio|Unprofiled paired layer ratio|Geometry match|",
         "|---:|---:|---:|---:|---:|---|"]
 for row in cost_model:
  lines.append(f'|{row["rep"]}|{row["baseline_conv_fraction"]*100:.1f}%|{row["amdahl_layer_gain"]:.3f}×|{row["profiled_layer_gain"]:.3f}×|{row["unprofiled_paired_layer_gain"]:.3f}×|{row["geometry_match"]}|')
lines+=["","Batch kernel/layer clocks are cumulative across each offered cohort; E2E is the median request. Output or execution-geometry changes limit causal attribution of E2E differences."]
(DEST/"SUMMARY.md").write_text("\n".join(lines)+"\n")
print(json.dumps(dict(geometry_matched_paired_gm=overall,matched_counts=matched_counts,
 as_served_e2e_gm={v:{m:all_observed[v][m] for m in ("e2e-prefill","e2e-decode","e2e-total")} for v in VARIANTS},
 geometry_mismatches=len(geometry_mismatches),baseline_geometry_mismatches=len(baseline_geometry_mismatches),
 output_matches=output_matches,
 diagnostic=diag,cost_model=cost_model),indent=2))
