"""Final correctness, version and host-isolation audit; A/A is descriptive."""
from pathlib import Path
import hashlib,json,statistics
assert Path("/.dockerenv").exists()
HERE=Path(__file__).resolve().parent;CLEAN=HERE.parent/"paper_clean_20261207"
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def expand(s):
 out=set()
 for x in s.split(","):
  if x:
   a=list(map(int,x.split("-")));out.update(range(a[0],a[-1]+1))
 return out
def host_summary(root,worker,reserved):
 frames={};columns=None
 for line in (root/"host.mpstat").read_text().splitlines():
  fields=line.split()
  if "CPU" in fields and "%idle" in fields:columns=fields[fields.index("CPU"):];continue
  if not columns or len(fields)<=len(columns):continue
  prefix=fields[:-len(columns)]
  if any(x.lower().startswith(("average","平均")) for x in prefix):continue
  r=dict(zip(columns,fields[-len(columns):]))
  if r["CPU"].isdigit():frames.setdefault(" ".join(prefix),{})[int(r["CPU"])]=100-float(r["%idle"])
 assert frames
 def group(cpus):
  values=[f[c] for f in frames.values() for c in cpus if c in f]
  assert values
  means=[statistics.mean(f[c] for c in cpus if c in f) for f in frames.values()]
  return {"mean_busy_pct":statistics.mean(values),"peak_cpu_interval_busy_pct":max(values),"peak_group_mean_busy_pct":max(means)}
 return {"intervals":len(frames),"interval_seconds":10,"compute_smt_siblings":group({c+120 for c in worker}),
  "housekeeping":group(set(range(240))-reserved),"scope":"100-%idle; includes IRQ/kernel/iowait. Background DDR/LLC traffic is not directly measured."}
def audit(root,config,expected_loads=3):
 from analyze_priority import analyze
 root=Path(root);data=analyze(root,config);P=config["cores"]
 campaign=json.loads((root/"campaign.json").read_text())
 assert campaign["complete"] and campaign["requested_loads"]==expected_loads and len(campaign["loads"])==expected_loads
 restore=json.loads((root/"isolation/restored.json").read_text())
 assert restore["complete"] and not restore["errors"] and not restore["affinity_mismatches"],restore
 ready=json.loads((root/"isolation/ready.json").read_text())
 snapshot=json.loads((root/"isolation/snapshot.json").read_text())
 worker=[range(8,40),range(48,80),range(88,120)];worker=[worker[i%3][i//3] for i in range(P)]
 reserve=set(worker)|set(range(116,120));reserve|={c+120 for c in tuple(reserve)}
 assert expand(ready["audit"]["bench_cpuset"])==reserve
 assert snapshot["allocated_compute_cores"]==P and snapshot["worker_cpu_order"]==worker
 audits=[];kernel=nonrunnable=exit_frames=pf_cleanup_frames=0
 for line in (root/"isolation/audits.jsonl").read_text().splitlines():
  r=json.loads(line);audits.append(r)
  assert not r["outside_userspace_overlap"]
  assert expand(r["bench_cpuset"])==expand(r["parent_cpuset"])==reserve
  assert r["parent_cpu_exclusive"]==r["cpu_exclusive_flag"]=="1"
  kernel=max(kernel,len(r["kernel_overlap"]));nonrunnable=max(nonrunnable,len(r.get("nonrunnable_userspace",[])))
  transitions=r.get("verified_exempt_exit_transitions",[])
  exit_frames+=bool(transitions)
  for transition in transitions:
   if transition["verified_reason"]=="pf_exiting_kernel_cleanup":
    assert transition["verified_flags"]&4;pf_cleanup_frames+=1
 assert audits and not (root/"isolation/session_error.json").exists()
 topology={}
 for cpu in reserve:
  p=Path(f"/sys/devices/system/cpu/cpu{cpu}/topology")
  topology[cpu]={"siblings":sorted(expand((p/"thread_siblings_list").read_text().strip())),
   "core":int((p/"core_id").read_text()),"socket":int((p/"physical_package_id").read_text())}
 assert len({(t["socket"],t["core"]) for t in topology.values()})==P+4
 assert all(set(t["siblings"])<=reserve for t in topology.values())
 receipt=json.loads((CLEAN/"build_receipt.json").read_text())
 for file,key in (("graph.cpp","source_sha256"),("gpu_v7_audit.cpp","gpu_audit_source_sha256")):assert sha(CLEAN/file)==receipt[key]
 assert sha(receipt["binary"])==receipt["binary_sha256"]
 assert sha(Path(receipt["binary"]).parent/"kda_paper_gpu_v7_audit.so")==receipt["gpu_audit_binary_sha256"]
 assert sha(Path(receipt["binary"]).parent/"affinity.so")==receipt["affinity_binary_sha256"]
 for rel,h in receipt["dependencies"].items():assert sha(Path("/workspace/.cache/torch_extensions")/rel)==h
 for name,expected in campaign["source_sha256"].items():
  assert sha(HERE/name)==expected
 statuses=[];images=set();revisions=set();balanced_numeric=[];capped_numeric=[];t8_numeric=[]
 for folder in sorted(root.glob("load[0-9]*")):
  s=json.loads((folder/"status.json").read_text());statuses.append(s)
  assert s["complete"] and s["main_executed"] and "error" not in s
  assert s["config_sha256"]==campaign["config_sha256"] and s["native_receipt"]==receipt
  assert s["priority_runner_sha256"]==sha(HERE/s.get("priority_runner_name","run_serving_priority.py"))
  if campaign.get("continuous_isolation_guard"):
   guard=json.loads((root/f"load{s['load']}/guarded_runner_receipt.json").read_text())
   assert guard["complete"] and not guard["failure"] and guard["checks"]>0 and guard["interval_seconds"]<=.2
   for name,h in guard["source_sha256"].items():assert sha(HERE/name)==h

  for name,h in s.get("additional_source_sha256",{}).items():assert sha(HERE/name)==h
  if "balanced_native_receipt" in s:
   br=s["balanced_native_receipt"];assert br["complete"] and sha(br["source"])==br["source_sha256"] and sha(br["binary"])==br["binary_sha256"]
   bn=json.loads((root/f"balanced_numeric_load{s['load']}.json").read_text());assert bn["complete"] and bn["native_receipt"]==br
   assert all(e["bitwise"] and e["finite"] for r in bn["records"] for e in r["errors"])
   assert len(bn["actual_head_owners"])==2 and all(r["active_cpus"]==worker[:32] and r["domains"]==[11,11,10] for r in bn["actual_head_owners"])
   for name,h in bn["capture_sha256"].items():assert sha(name)==h
   balanced_numeric.append({"load":s["load"],"records":len(bn["records"]),"source_sha256":bn["validation_source_sha256"]})
  if "t8_native_receipt" in s:
   tr=s["t8_native_receipt"];assert tr["complete"] and sha(tr["source"])==tr["source_sha256"] and sha(tr["binary"])==tr["binary_sha256"]
   tn=json.loads((root/f"t8_numeric_load{s['load']}.json").read_text())
   assert tn["complete"] and tn["native_receipt"]==tr and tn["validation_source_sha256"]==sha(HERE/"validate_t8.py")
   assert {r["variant"] for r in tn["records"]}=={"S3","T8"} and all(e["bitwise"] and e["finite"] for r in tn["records"] for e in r["errors"])
   for name,h in tn["capture_sha256"].items():assert sha(name)==h
   t8_numeric.append({"load":s["load"],"records":len(tn["records"]),"source_sha256":tn["validation_source_sha256"]})
  if "capped_native_receipt" in s:
   cr=s["capped_native_receipt"];assert cr["complete"] and sha(cr["source"])==cr["source_sha256"] and sha(cr["binary"])==cr["binary_sha256"]
   cn=json.loads((root/f"capped_numeric_load{s['load']}.json").read_text())
   assert cn["complete"] and cn["native_receipt"]==cr and cn["validation_source_sha256"]==sha(HERE/"validate_capped.py")
   assert {r["batch"] for r in cn["records"]}=={1,4}
   for r in cn["records"]:
    assert r["steps"]==64 and r["effective_threads"]==min(P,r["batch"]*32) and r["same_packed_cache_and_output_buffers"]
    assert all(v==0 for v in r["workspace_counter_delta"].values()) and all(all(step[k] for k in ("output_bitwise","conv_state_bitwise","recurrent_state_bitwise","finite")) for step in r["step_checks"])
   for name,h in cn["capture_sha256"].items():assert sha(name)==h
   capped_numeric.append({"load":s["load"],"records":len(cn["records"]),"source_sha256":cn["validation_source_sha256"]})
  for name,h in s["source_sha256"].items():assert sha(CLEAN/name)==h
  assert s["environment"]["OMP_WAIT_POLICY"]=="ACTIVE"
  images.add(s["image_digest"]);revisions.add(s["model_revision"])
  numeric=json.loads((root/f"numeric_load{s['load']}.json").read_text())
  for name,h in numeric["capture_sha256"].items():assert sha(name)==h
 assert len(statuses)==len(data["numeric"])==expected_loads
 assert images=={snapshot["containers"]["amx-a3b-bench-isolated"]["image"]} and len(revisions)==1
 assert snapshot["containers"]["amx-a3b-bench-isolated"]["init"] is True
 # Ensure isolation covered the full collection, not just individual timings.
 assert snapshot["started_unix"]<=min(s["started_unix"] for s in statuses)
 assert restore["ended_unix"]>=max(s["finished_unix"] for s in statuses)
 assert max(r["unix"] for r in audits)+30>=max(s["finished_unix"] for s in statuses)
 host=host_summary(root,worker,reserve)
 result={"complete":True,"publication_accepted":expected_loads==3 and data["collection_complete"],
  "acceptance_scope":"This configured study only; one-load scaling sessions require three-block aggregate audit.",
  "expected_loads":expected_loads,"main_requests":data["main_requests"],"audited_forward_windows":data["audited_forward_windows"],
  "token_parity":True,"prompt_sha256":True,"prompts_distinct":True,"numerical_nrms_pass":True,
  "steady_workspace_growth":0,"pool_miss":0,"direct_paired_only":True,"aa_auto_abort":False,
  "aa_summary":[{k:r[k] for k in ("case","metric","median_aa_pct","max_aa_pct","passed_pairs_5pct","passed_pairs_10pct","total_pairs","load_min","load_max")} for r in data["rows"]],
  "worker_cpus_balanced":{"physical":P,"order":worker,"prefix32_domains":[11,11,10],"domain_counts":[sum(c//40==d for c in worker) for d in range(3)]},
  "omp_env":{"OMP_NUM_THREADS":str(P),"OMP_THREAD_LIMIT":str(P),"OMP_WAIT_POLICY":"ACTIVE","OMP_PROC_BIND":"true","OMP_PLACES":",".join("{"+str(c)+"}" for c in worker)},
  "host_idle_check":host,"load_host_checks":[{"load":s["load"],"before":s.get("host_before"),"after":s.get("host_after")} for s in statuses],
  "isolation":{"audit_frames":len(audits),"reserved_physical":P+4,"reserved_logical":len(reserve),"outside_userspace_overlap_zero":True,
   "cpu_exclusive":True,"max_kernel_bound_exceptions":kernel,"max_nonrunnable_userspace":nonrunnable,"verified_exit_frames":exit_frames,"verified_pf_exiting_cleanup_records":pf_cleanup_frames,"restore_complete":True},
  "source_and_binary_sha256":{"native":receipt,"measurement":campaign["source_sha256"],"config":campaign["config_sha256"],"image":sorted(images),"model_revision":sorted(revisions)},
  "input_provenance":statuses[0]["input_provenance"],"numeric":data["numeric"],
  "continuous_isolation_guard":bool(campaign.get("continuous_isolation_guard")),
  "direct_t8_check":{"enabled":"t8_native_receipt" in statuses[0],"native_receipt":statuses[0].get("t8_native_receipt"),"additional_numeric":t8_numeric},
  "capped_decode_fix":{"enabled":"capped_native_receipt" in statuses[0],"native_receipt":statuses[0].get("capped_native_receipt"),"additional_numeric":capped_numeric},
  "balanced_head_owner_fix":{"enabled":"balanced_native_receipt" in statuses[0],"native_receipt":statuses[0].get("balanced_native_receipt"),"additional_numeric":balanced_numeric,
   "actual_owner_domains":[11,11,10] if "balanced_native_receipt" in statuses[0] else None}}
 (root/"host_summary.json").write_text(json.dumps(host,indent=2)+"\n")
 (root/"publication_check.json").write_text(json.dumps(result,indent=2)+"\n")
 return data,result
