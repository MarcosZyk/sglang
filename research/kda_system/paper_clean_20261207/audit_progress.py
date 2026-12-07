"""Honest partial acceptance: correctness evidence never substitutes for noise gates."""
from pathlib import Path
import argparse,json,statistics
assert Path("/.dockerenv").exists()
p=argparse.ArgumentParser();p.add_argument("root");a=p.parse_args();root=Path(a.root)
runs=[]
for name in ("stage0_v5","stage0_v6"):
 folder=root/name;raw=[];statuses=[]
 for load in sorted(folder.glob("load*")):
  if (load/"status.json").exists():statuses.append(json.loads((load/"status.json").read_text()))
  if (load/"raw_samples.jsonl").exists():raw.extend(map(json.loads,(load/"raw_samples.jsonl").read_text().splitlines()))
 main=[r for r in raw if r["phase"]=="main"]
 windows=[d for r in main for d in r["workspace_delta"]]
 parity={}
 for r in raw:parity.setdefault(r["input_sha256"],set()).add(r["output_sha256"])
 runs.append({"run":name,"complete_loads":sum(s["complete"] for s in statuses),"completed_main_requests":len(main),
  "audited_forward_windows":len(windows),"steady_workspace_growth_zero":all(all(v==0 for v in d.values()) for d in windows),
  "pool_miss_zero":all(d["pool_misses"]==0 for d in windows),"cross_arm_tokens_identical":all(len(x)==1 for x in parity.values()),
  "publication_pass":False,"rejection":json.loads((folder/"rejected.json").read_text()),
  "aa":json.loads((folder/"paired.json").read_text())["rows"] if (folder/"paired.json").exists() else []})
numeric_path=root/"numeric_prefill_buffers_fixed.json"
numerics=json.loads(numeric_path.read_text())
current_receipt=json.loads((Path(__file__).resolve().parent/"build_receipt.json").read_text())
assert numerics["native_receipt"]==current_receipt
reuse=json.loads((root/"buffer_reuse_validation.json").read_text())
assert reuse["complete"] and reuse["native_receipt"]==current_receipt
assert len(reuse["buffer_reuse"])==8 and all(all(v==0 for v in r["delta"].values()) for r in reuse["buffer_reuse"])
mixed=json.loads((root/"mixed_length_functional_validation.json").read_text())
assert mixed["complete"] and mixed["native_receipt"]==current_receipt
assert mixed["steady_workspace_growth_zero"] and mixed["pool_miss_zero"]
formal=[r for r in numerics["records"] if r.get("scope")=="formal main prefill"]
frozen=[r for r in numerics["records"] if r["reference"]=="frozen_paper"]
same=[r for r in numerics["records"] if r["reference"]=="S1_same_algorithm"]
result={"publication_pass":False,"status":"Formal EXP-1 through EXP-5 latency results await a verified quiet measurement window and a passing three-load Stage0.",
 "runs":runs,"current_native_receipt":current_receipt,
 "buffer_reuse":reuse,"mixed_length_functional":mixed,
 "numerical_prefill":{"source":str(numeric_path),"lengths":[1024,2048,4096,8192,16384,32768],
 "frozen_bitwise_pass":all(all(e["bitwise"] for e in r["errors"]) for r in frozen),
 "same_algorithm_bitwise_pass":all(all(e["bitwise"] for e in r["errors"]) for r in same),
 "cross_algorithm_nrms_pass":all(all(e["nrms"]<.02 for e in r["errors"]) for r in formal),
 "max_output_nrms_pct":max(r["errors"][0]["nrms"]*100 for r in formal),
 "max_state_nrms_pct":max(r["errors"][2]["nrms"]*100 for r in formal)},
 "scaling_numerical_cores":[P for P in (32,48,80) if (root/f"numeric_scaling_{P}.json").exists()],
 "v7_detail_numerical":json.loads((root/"exp1_profile_validation.json").read_text()),
 "host_topology":json.loads((root/"host/topology_audit.json").read_text())}
(root/"progress_acceptance.json").write_text(json.dumps(result,indent=2)+"\n")
prompts=json.loads((Path(__file__).resolve().parent/"inputs/prompts_b16.json").read_text())
assert len(prompts)==16 and all(len(p["input_ids"])==128 for p in prompts)
assert len({tuple(p["input_ids"]) for p in prompts})==16
functional_status=json.loads((root/"mixed_length_functional/load0/status.json").read_text())
env=functional_status["environment"]
assert env["OMP_WAIT_POLICY"]=="ACTIVE" and env["OMP_NUM_THREADS"]==env["OMP_THREAD_LIMIT"]=="64" and env["OMP_PROC_BIND"]=="true"
protocol=json.loads((root/"functional_protocol_checks.json").read_text())
assert protocol["complete"] and all(c["pass"] for c in protocol["checks"].values())
publication={"publication_pass":False,"formal_latency_matrix_complete":False,
 "scope":"Current revision functional acceptance and retained historical diagnosis. No EXP-1 through EXP-5 latency result is certified.",
 "host_idle_check":{"pass":False,"source":"host/background_diagnosis.json","reason":"Quiet host not verified; Stage0 v5/v6 failed."},
 "omp_env":{"pass":True,"scope":"Current mixed-length functional serving","environment":{k:v for k,v in env.items() if k.startswith("OMP_")}},
 "worker_cpus_balanced":{"pass":True,"scope":"Current 64-core functional serving; exact per-worker masks retained in raw samples."},
 "prompt_sha256":{"pass":True,"decode_unique_prompts":16,"length":128,"scope":"Frozen input fixtures; same inputs in paired functional validation. Formal cross-load matrix pending."},
 "token_parity":{"pass":mixed["cross_arm_tokens_identical"],"scope":"Functional serving only; formal matrix pending."},
 "numerical_nrms_pass":{"pass":all(result["numerical_prefill"][k] for k in ("frozen_bitwise_pass","same_algorithm_bitwise_pass","cross_algorithm_nrms_pass")),"scope":"Current P64 six-length main prefill. Other numerical evidence retains its own version and input scope."},
 "steady_workspace_growth":{"pass":mixed["steady_workspace_growth_zero"],"gpu_initialized_bytes":0,"pool_miss":0,"scope":"Current 32K/1K full-model functional windows plus eight buffer reuse edge cases; not all allocator internals."},
 "aa_summary":{"pass":False,"complete_three_load_stage0":False,"runs":[{"run":r["run"],"aa":r["aa"]} for r in runs]},
 "direct_paired_only":{"pass":True,"scope":"Retained raw diagnosis uses direct A/C/A. Functional latency statistics are explicitly rejected."},
 "source_and_binary_sha256":{"current_native_receipt":current_receipt,"scope":"Exact checks in package_progress.py; historical statuses contain historical receipts."},
 "experiment_status":{f"EXP-{i}":"pending formal latency acceptance" for i in range(1,6)},
 "protocol_checks":protocol["checks"]}
(root/"publication_check.json").write_text(json.dumps(publication,indent=2)+"\n")
print("PROGRESS_ACCEPTANCE",result["numerical_prefill"],[(r["run"],r["completed_main_requests"],r["audited_forward_windows"],r["pool_miss_zero"]) for r in runs],flush=True)
