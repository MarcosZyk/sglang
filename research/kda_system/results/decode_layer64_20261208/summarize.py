"""Validate and export one P64 cold-data layer sweep. Run after restoration in Docker."""
from pathlib import Path
import argparse,csv,hashlib,json,statistics,tarfile
assert Path("/.dockerenv").exists()
p=argparse.ArgumentParser();p.add_argument("--run",type=Path,required=True);args=p.parse_args()
root=Path(__file__).resolve().parent;pkg=root.parents[1];run=args.run;r=run/"load0"
sha=lambda p:hashlib.sha256(p.read_bytes()).hexdigest()
read=lambda p:json.loads(p.read_text())
lines=lambda p:[json.loads(s) for s in p.read_text().splitlines()]
def write(name,value):(root/name).write_text(json.dumps(value,indent=2)+"\n")
def csvwrite(name,rows):
 with (root/name).open("w",newline="") as f:
  w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
s=read(r/"status.json");rest=read(run/"isolation/restored.json");cfg=s["config"]
assert s["complete"] and s["server_exited"] and s["sampling_complete"] and not s["isolation_failure"]
assert rest["complete"] and not rest["errors"] and not rest["affinity_mismatches"]
assert cfg["cores"]==64 and cfg["decode_layer_clock"] and cfg["decode_cpp_clock"]
assert cfg["fixed_projection"] and cfg["decode_cache_policy"]=="cold_all" and cfg["worker_order"]=="interleaved"
assert not any(cfg.get(k) for k in ("decode_diagnostics","decode_cost_diagnostics","decode_design_diagnostics","capture"))
assert [j["batch"] for j in cfg["jobs"]]==[1,2,4,8,16] and all(j["contrast"]==["Base","FuseRow1"] for j in cfg["jobs"])
assert len(s["pairs"])==15 and s["sample_count"]==65 and s["openmp_runtime"]=="iomp"
for rel,digest in s["source_sha256"].items():assert sha(pkg/rel)==digest,(rel,"Source changed after run")
receipt=s["native_receipt"]["libraries"]
for library in ("kda_decode_custom_20261202","kda_gate_projection"):
 binaries=list((pkg/"build/native"/library).glob("*.so"))
 assert len(binaries)==1 and sha(binaries[0])==receipt[library]["binary_sha256"]
assert receipt["kda_decode_custom_20261202"]["source_sha256"]==sha(pkg/"native/decode.cpp")
functional=read(root/"functional.json");assert functional["complete"] and functional["performance_samples"]==0
assert functional["source_sha256"]["native/decode.cpp"]==receipt["kda_decode_custom_20261202"]["source_sha256"]
raw=lines(r/"raw_samples.jsonl");traces=lines(r/"layer_trace.jsonl");models=lines(r/"model_trace.jsonl")
index={x["sample"]:x for x in raw};assert len(index)==len(raw)==65
main=[x for x in raw if x["phase"]=="main"];assert len(main)==45
plan=s["cpu_plan"]
for x in raw:
 assert x["workers"]["threads"]==64 and x["workers"]["worker_cpus"]==plan["worker_cpus"]
 assert x["workers"]["worker_affinity_counts"]==[1]*64
for m in models:
 if m["mode"]=="DECODE":
  assert m["cold_decode_calls"]==m["kda_calls"]==20 and m["decode_cache_policy"]=="cold_all"
  assert m["gate_projection"]=="fixed_team_amx" and m["gate_projection_verified_modules_for_batch"]==20
for x in main:
 st=[t for t in traces if t["control"]["sample"]==x["sample"]]
 assert [t["mode"] for t in st]==["EXTEND"]+["DECODE"]*63
 assert x["coverage"]=={"extend":1,"decode":63,"batch":x["job"]["batch"],"input_length":128,"cached_tokens":0}
 assert all(v==0 for i in x["workspace_measured_indices"] for v in x["workspace_delta"][i].values())
 for t in st[1:]:
  c=t["decode_cache"];excluded=t["cache_excluded_ns"]/1e6
  assert t["cache_excluded_calls"]==1 and c["preparation_ns"]<=t["cache_excluded_ns"]
  assert c["policy"]=="cold_all" and c["outside_cpp_clock"] and c["no_team_prime"] and c["flushed_bytes"]>0
  assert t["decode_cpp_recorded_calls"]==20 and t["tokens"]==t["batch_size"]==c["active_slots"]==x["job"]["batch"]
  assert t["operator_calls"]==1 and "cost_report" not in t and "decode_native_diagnostic_ms" not in t
  assert abs(t["layer_ms"]-excluded-t["layer_cache_excluded_ms"])<1e-12
  assert abs(t["operator_ms"]-excluded-t["operator_cache_excluded_ms"])<1e-12
  assert 0<t["decode_cpp_kernel_ms"]<=t["operator_cache_excluded_ms"]<=t["layer_cache_excluded_ms"]
 for metric,field in (("decode_cpp_kernel_ms","decode_cpp_kernel_ms"),("layer1_cache_excluded_ms","layer_cache_excluded_ms"),
                      ("decode_operator_cache_excluded_ms","operator_cache_excluded_ms")):
  assert abs(statistics.mean(t[field] for t in st[1:])-x["metrics"][metric])<1e-12
paired=read(r/"paired.json");pairs=[];rows=[];distributions=[]
for job in cfg["jobs"]:
 B=job["batch"];case=job["id"];selected=[x for x in main if x["case"]==case]
 assert len(selected)==9 and len({x["input_sha256"] for x in selected})==len({x["output_sha256"] for x in selected})==1
 for pair in (p for p in s["pairs"] if p["case"]==case):
  arms=pair["arms"];assert [a["role"] for a in arms]==["A1","C","A2"] and all(len(a["samples"])==1 for a in arms)
  a,c,b=[index[arm["samples"][0]]["metrics"] for arm in arms]
  kb=(a["decode_cpp_kernel_ms"]+b["decode_cpp_kernel_ms"])/2;kc=c["decode_cpp_kernel_ms"]
  lb=(a["layer1_cache_excluded_ms"]+b["layer1_cache_excluded_ms"])/2;lc=c["layer1_cache_excluded_ms"]
  ob=(a["decode_operator_cache_excluded_ms"]+b["decode_operator_cache_excluded_ms"])/2;oc=c["decode_operator_cache_excluded_ms"]
  assert lb>kb and lc>kc and lb-(kb-kc)>0
  pairs.append({"batch":B,"round":pair["round"],"base_kernel_us":kb*1000,"native_kernel_us":kc*1000,
   "kernel_speedup":kb/kc,"base_layer_us":lb*1000,"native_layer_us":lc*1000,"layer_speedup":lb/lc,
   "base_operator_us":ob*1000,"native_operator_us":oc*1000,"base_kernel_fraction_pct":100*kb/lb,
   "native_kernel_fraction_pct":100*kc/lc,"base_operator_fraction_pct":100*ob/lb,
   "kernel_saved_us":(kb-kc)*1000,"layer_saved_us":(lb-lc)*1000,
   "nonkernel_saved_us":((lb-kb)-(lc-kc))*1000,
   "amdahl_layer_speedup":lb/(lb-(kb-kc)),"free_kernel_layer_speedup":lb/(lb-kb),
   "layer_aa_pct":100*abs(a["layer1_cache_excluded_ms"]-b["layer1_cache_excluded_ms"])/lb,
   "kernel_aa_pct":100*abs(a["decode_cpp_kernel_ms"]-b["decode_cpp_kernel_ms"])/kb})
 values=[p for p in pairs if p["batch"]==B];assert len(values)==3
 med=lambda key:statistics.median(p[key] for p in values)
 rows.append({"cores":64,"batch":B,"base_kernel_us":med("base_kernel_us"),"native_kernel_us":med("native_kernel_us"),
  "kernel_paired_speedup":med("kernel_speedup"),"base_layer_us":med("base_layer_us"),"native_layer_us":med("native_layer_us"),
  "layer_paired_speedup":med("layer_speedup"),"base_kernel_fraction_pct":med("base_kernel_fraction_pct"),
  "native_kernel_fraction_pct":med("native_kernel_fraction_pct"),"base_operator_fraction_pct":med("base_operator_fraction_pct"),
  "kernel_paired_saved_us":med("kernel_saved_us"),"layer_paired_saved_us":med("layer_saved_us"),
  "nonkernel_paired_saved_us":med("nonkernel_saved_us"),"amdahl_layer_speedup":med("amdahl_layer_speedup"),
  "free_kernel_layer_speedup":med("free_kernel_layer_speedup"),"layer_aa_max_pct":max(p["layer_aa_pct"] for p in values),
  "kernel_aa_max_pct":max(p["kernel_aa_pct"] for p in values),"pairs":3})
 for variant in ("Base","FuseRow1"):
  ts=[t for t in traces if t["control"]["case"]==case and t["control"]["phase"]=="main" and t["control"]["variant"]==variant and t["mode"]=="DECODE"]
  assert len(ts)==(378 if variant=="Base" else 189)
  for metric in ("layer_cache_excluded_ms","decode_cpp_kernel_ms"):
   z=sorted(t[metric]*1000 for t in ts)
   distributions.append({"batch":B,"variant":variant,"metric":metric,"steps":len(z),"mean_us":statistics.mean(z),
    "median_us":statistics.median(z),"p95_us":z[round((len(z)-1)*.95)],"p99_us":z[round((len(z)-1)*.99)],"max_us":max(z)})
 for metric,newkey in (("decode_cpp_kernel_ms","kernel_paired_speedup"),("layer1_cache_excluded_ms","layer_paired_speedup")):
  old=next(p for p in paired["rows"] if p["case"]==case and p["metric"]==metric)
  assert abs(old["paired_ratio"]-rows[-1][newkey])<1e-12
audits=lines(run/"isolation/audits.jsonl");outside=max(len(a["outside_userspace_overlap"]) for a in audits);assert outside==0
csvwrite("layer_batches.csv",rows);csvwrite("layer_pairs.csv",pairs);csvwrite("step_distribution.csv",distributions)
write("layer_batches.json",{"complete":True,"rows":rows,"cache_policy":"cold_all",
 "layer_scope":"Full selected decoder layer excluding complete benchmark cache hook, normal projections/bridge/MLP/dispatch included",
 "kernel_scope":"Complete C++ short-conv/recurrence/norm including normal fork/join; bridge/projection/cache hook excluded",
 "selection":"layer_idx=1 KDA decoder layer, 63 actual DECODE steps per request, EXTEND excluded",
 "formula":"Per request mean; median over 3 direct A/C/A pairs. Component fractions and Amdahl estimates are computed within each pair.",
 "all_samples_preserved":True,"aa_is_descriptive":True,"automatic_reruns":False})
write("verification.json",{"complete":True,"publication_accepted":True,"scope":"Selected decode layer and same-request kernel component under explicit cold_all",
 "points":5,"pairs":15,"model_loads":1,"recorded_requests":65,"main_requests":45,"main_steps":45*63,
 "full_hook_excluded_once_per_layer":True,"all20_kda_calls_cold_per_decode":True,"main_workspace_growth_zero":True,
 "actual_workers":64,"worker_single_cpu_affinity":True,"outside_userspace_overlap_max":outside,
 "restoration_complete":True,"all_samples_preserved":True,"source_sha256":s["source_sha256"],
 "native_receipt":s["native_receipt"],"analyzer_sha256":sha(Path(__file__))})
write("provenance.json",{"config":cfg,"cpu_plan":plan,"source_sha256":s["source_sha256"],"native_receipt":s["native_receipt"],
 "model_revision":s["model_revision"],"image_digest":s["image_digest"],"openmp_library_sha256":s["openmp_library_sha256"],
 "input_sha256":s["input_sha256"],"output_sha256":s["output_sha256"],"functional_sha256":sha(root/"functional.json"),
 "status_sha256":sha(r/"status.json"),"restoration_sha256":sha(run/"isolation/restored.json"),"analyzer_sha256":sha(Path(__file__))})
archive=root/"raw_p64.tar.gz"
with tarfile.open(archive,"w:gz") as tar:tar.add(run,arcname="p64")
write("raw_manifest.json",{"archives":[{"path":archive.name,"bytes":archive.stat().st_size,"sha256":sha(archive),
 "amx_absolute_path":"/home/zhouyukun.zyk/agent-benchmark/projects/amx-auto-research/research/kda_system/results/decode_layer64_20261208/"+archive.name}]})
latex=["\\begin{tabular}{rrrrrrr}","\\toprule","Batch & Base layer ($\\mu$s) & Native layer ($\\mu$s) & Layer speedup & Kernel speedup & Kernel share & Amdahl \\\\","\\midrule"]
for row in rows:
 latex.append(f'{row["batch"]} & {row["base_layer_us"]:.2f} & {row["native_layer_us"]:.2f} & {row["layer_paired_speedup"]:.3f}$\\times$ & {row["kernel_paired_speedup"]:.3f}$\\times$ & {row["base_kernel_fraction_pct"]:.2f}\\% & {row["amdahl_layer_speedup"]:.3f}$\\times$ \\\\')
latex+=["\\bottomrule","\\end{tabular}"];(root/"layer_table.tex").write_text("\n".join(latex)+"\n")
print(json.dumps({"complete":True,"points":len(rows),"layer_speedups":[r["layer_paired_speedup"] for r in rows],
 "kernel_shares_pct":[r["base_kernel_fraction_pct"] for r in rows]}),flush=True)
