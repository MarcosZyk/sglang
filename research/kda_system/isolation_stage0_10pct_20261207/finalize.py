"""Audit Stage0 measurements, CPU isolation, restoration and immutable runtime."""
from pathlib import Path
import argparse,csv,gzip,hashlib,json,math,statistics
assert Path("/.dockerenv").exists()
HERE=Path(__file__).resolve().parent;CLEAN=HERE.parent/"paper_clean_20261207"
p=argparse.ArgumentParser();p.add_argument("--run",required=True);a=p.parse_args()
ROOT=Path("/workspace/reports/kda_system/isolation_stage0_10pct_20261207")/a.run
from analyze_stage0 import analyze
data=analyze(ROOT)
restore=json.loads((ROOT/"isolation/restored.json").read_text());assert restore["complete"],restore
assert not restore["errors"] and not restore["affinity_mismatches"],restore
ready=json.loads((ROOT/"isolation/ready.json").read_text())
def expand(s):
 result=set()
 for chunk in s.split(","):
  if chunk:
   bounds=list(map(int,chunk.split("-")));result.update(range(bounds[0],bounds[-1]+1))
 return result
reserve=expand(ready["audit"]["bench_cpuset"]);assert len(reserve)==136
assert ready["audit"]["parent_cpu_exclusive"]==ready["audit"]["cpu_exclusive_flag"]=="1"
assert not ready["audit"]["outside_userspace_overlap"]
audits=0;kernel_exceptions=0;nonrunnable_max=0;verified_exit_frames=0
for line in (ROOT/"isolation/audits.jsonl").read_text().splitlines():
 row=json.loads(line);audits+=1;kernel_exceptions=max(kernel_exceptions,len(row["kernel_overlap"]))
 nonrunnable_max=max(nonrunnable_max,len(row.get("nonrunnable_userspace",[])))
 verified_exit_frames+=bool(row.get("verified_exempt_exit_transitions"))
 assert not row["outside_userspace_overlap"]
 assert expand(row["bench_cpuset"])==reserve and expand(row["parent_cpuset"])==reserve
 assert row["parent_cpu_exclusive"]==row["cpu_exclusive_flag"]=="1"
assert audits and not (ROOT/"isolation/session_error.json").exists()
sha=lambda path:hashlib.sha256(Path(path).read_bytes()).hexdigest()
receipt=json.loads((CLEAN/"build_receipt.json").read_text())
assert sha(CLEAN/"graph.cpp")==receipt["source_sha256"] and sha(CLEAN/"gpu_v7_audit.cpp")==receipt["gpu_audit_source_sha256"]
assert sha(receipt["binary"])==receipt["binary_sha256"]
assert sha(Path(receipt["binary"]).parent/"kda_paper_gpu_v7_audit.so")==receipt["gpu_audit_binary_sha256"]
for rel,expected in receipt["dependencies"].items():assert sha(Path("/workspace/.cache/torch_extensions")/rel)==expected
images=set();revisions=set()
campaign=json.loads((ROOT/"campaign.json").read_text())
# The post-run archive writer is independent of the frozen measurement code.
for name in ("run_stage0.py","analyze_stage0.py","isolation_control.py","exempt_exit_guard.py"):
 assert sha(HERE/name)==campaign["source_sha256"][name]
config_sha=sha(HERE/"stage0.json")
for folder in ROOT.glob("load[0-9]*"):
 status=json.loads((folder/"status.json").read_text())
 assert status["native_receipt"]==receipt
 assert status["config_sha256"]==config_sha
 assert status["config"]==json.loads((HERE/"stage0.json").read_text())
 for name,expected in status["source_sha256"].items():assert sha(CLEAN/name)==expected
 images.add(status["image_digest"]);revisions.add(status["model_revision"])
snapshot=json.loads((ROOT/"isolation/snapshot.json").read_text())
assert images=={snapshot["containers"]["amx-a3b-bench-isolated"]["image"]} and len(revisions)==1
assert snapshot["containers"]["amx-a3b-bench-isolated"]["init"] is True
topology={}
for c in reserve:
 base=Path(f"/sys/devices/system/cpu/cpu{c}/topology")
 topology[c]={"siblings":sorted(expand((base/"thread_siblings_list").read_text().strip())),
  "core":int((base/"core_id").read_text()),"socket":int((base/"physical_package_id").read_text())}
assert len({(t["socket"],t["core"]) for t in topology.values()})==68
assert all(set(t["siblings"])<=reserve for t in topology.values())
worker=[range(8,40),range(48,80),range(88,120)]
worker=[worker[i%3][i//3] for i in range(64)]
assert len({(topology[c]["socket"],topology[c]["core"]) for c in worker})==64
data.update(publication_accepted=data["stage0_measurement_gate_pass"],pending_final_audit=None,
 isolation={"outside_userspace_overlap_zero":True,
 "outside_userspace_scope":"Runnable or potentially runnable external threads; terminal Z/X states recorded separately","audit_frames":audits,"reserved_logical":136,"reserved_physical":68,
 "compute_workers":64,"compute_physical":64,"cpu_exclusive":True,"max_kernel_bound_exceptions":kernel_exceptions,
 "max_nonrunnable_userspace":nonrunnable_max,"verified_exempt_exit_audit_frames":verified_exit_frames,
 "restore_complete":True,"new_thread_inherited_masks_released":restore["new_thread_inherited_masks_released"]},
 source_image_model_reconciled=True,container_init=True,full_paper_matrix_complete=False)
(ROOT/"publication_check.json").write_text(json.dumps(data,indent=2)+"\n")
# Report the actual 10-second CPU samples. IRQ/kernel activity can remain.
frames={};columns=None
for line in (ROOT/"host.mpstat").read_text().splitlines():
 fields=line.split()
 if "CPU" in fields and "%idle" in fields:columns=fields[fields.index("CPU"):];continue
 if not columns or len(fields)<=len(columns):continue
 prefix=fields[:-len(columns)]
 if any(x.lower().startswith(("average","平均")) for x in prefix):continue
 r=dict(zip(columns,fields[-len(columns):]))
 if r["CPU"].isdigit():frames.setdefault(" ".join(prefix),{})[int(r["CPU"])]=100-float(r["%idle"])
siblings={c+120 for c in worker}
busy=[f[c] for f in frames.values() for c in siblings if c in f]
traffic={"intervals":len(frames),"compute_smt_siblings_mean_busy_pct":statistics.mean(busy),
 "compute_smt_siblings_peak_cpu_interval_busy_pct":max(busy),"scope":"100-%idle from host mpstat; includes IRQ/kernel/iowait and is not attributed to a particular timed request."}
(ROOT/"host_summary.json").write_text(json.dumps(traffic,indent=2)+"\n")
OUT=HERE/"evidence"/a.run;OUT.mkdir(parents=True,exist_ok=True)
manifest=[]
for source in sorted(ROOT.rglob("*")):
 if not source.is_file() or source.suffix in (".pt",".tmp"):continue
 target=OUT/"raw"/source.relative_to(ROOT);target.parent.mkdir(parents=True,exist_ok=True)
 raw=source.read_bytes()
 # Large host snapshots and logs are also archived without losing a byte.
 if source.suffix in (".jsonl",".log",".json",".mpstat"):
  target=target.with_suffix(target.suffix+".gz")
  with target.open("wb") as f:
   with gzip.GzipFile(fileobj=f,mode="wb",mtime=0) as z:z.write(raw)
 else:target.write_bytes(raw)
 manifest.append({"source":str(source),"artifact":str(target.relative_to(OUT)),"raw_sha256":hashlib.sha256(raw).hexdigest(),
 "artifact_sha256":sha(target),"raw_bytes":len(raw)})
for name in ("publication_check.json","summary.csv","host_summary.json"):
 source=ROOT/name;(OUT/name).write_bytes(source.read_bytes())
lines=["# 整物理核隔离与 10% Stage0 门禁","","本轮只验收 Stage0 的 8K prefill、B1/B4 decode kernel/layer；不表示 EXP-1～5 正文矩阵已经完成。",
 f"用户授权门槛：max A/A≤10%；median 单独报告，原 max≤5% 且 median≤2% 判定保留。",
 f"Stage0 publication_accepted={str(data['publication_accepted']).lower()}。三次完整加载={str(data['complete_three_loads']).lower()}；{data['main_requests']} 个主请求、{data['audited_forward_windows']} 个 forward 窗口；所有原始样本保留。",
 "",
 "预留64计算物理核及4服务物理核的全部SMT线程，共136逻辑线程。计算仍为64个worker，前32个按既定CPU编号三组11/11/10绑定。独立根cgroup父/子排他标记均为1，外部可运行用户线程无预留核覆盖；终止状态Z/X单独记录，内核固定线程/不可迁移IRQ例外保留。",
 f"实验容器启用--init回收退出子进程；使用原镜像及原容器venv只读挂载，未改变原kernel。源码/二进制/image/model与冻结配置已核对；已观测样本跨arm/跨load token一致，主窗口workspace增长/pool miss均0；真实capture数值重放完成 {len(data['numeric'])}/3 次加载。", 
 "",
 "| 负载 | 指标 | 基线 ms | 候选 ms | 配对 GM × | 3-load × 范围 | median A/A % | max A/A % | ≤10% pairs | 原5%/2%通过 |",
 "|---|---|---:|---:|---:|---|---:|---:|---|---|"]
for r in data["required"]:
 lines.append(f"| {r['case']} | {r['metric']} | {r['baseline_ms']:.6f} | {r['candidate_ms']:.6f} | {r['paired_gm']:.4f} | {r['load_min']:.4f}–{r['load_max']:.4f} | {r['median_aa_pct']:.3f} | {r['max_aa_pct']:.3f} | {r['passed_pairs_10pct']}/{r['total_pairs']} | {r['original_stage0_gate']} |")
lines += ["",f"CPU隔离审计共 {audits} 帧。计算核SMT兄弟的10秒窗口平均 busy={traffic['compute_smt_siblings_mean_busy_pct']:.4f}%，单CPU窗口峰值={traffic['compute_smt_siblings_peak_cpu_interval_busy_pct']:.3f}%。这些是宿主采样摘要，不把单次时延偏差归因于特定进程。",
 "",f"实验结束后配置恢复 complete={restore['complete']}，原两个AMX容器cpuset与暂停状态恢复；新线程的临时继承限制已解除并单独记录。",
 "", "paired.json内保存每组A1/C/A2以及每加载中位数，收益均为同进程直接配对，不跨对照相乘。Decode仍使用已标注来源的互异ShareGPT请求，非ServeGen原文。",
 "", "原Stage0 v6的8K kernel max A/A为12.531%、layer为6.195%；这里的完整三加载结果与旧的部分加载诊断分开保留。", ""]
(OUT/"REPORT_CN.md").write_text("\n".join(lines))
(OUT/"file_manifest.json").write_text(json.dumps({"complete":True,"publication_accepted":data["publication_accepted"],
 "scope":"All raw request rows, failed/incomplete samples if any, helper snapshots and host monitoring preserved without filtering. Activation .pt stays on server with numerical SHA receipts.",
 "source_sha256":{p.name:sha(p) for p in HERE.glob("*") if p.is_file()},"artifacts":manifest},indent=2)+"\n")
print("ISOLATED_STAGE0_FINAL",data["publication_accepted"],data["main_requests"],data["audited_forward_windows"],traffic,flush=True)
