"""Keep task participation separate from scheduled CPU time and AMX peak utilization."""
from pathlib import Path
import ast,csv,hashlib,json,statistics,tarfile
assert Path("/.dockerenv").exists()
ROOT=Path("/workspace");HERE=Path(__file__).resolve().parent
DEST=ROOT/"reports/kda_system/core_worker_audit_20261204"
read=lambda p:json.loads(p.read_text());sha=lambda p:hashlib.sha256(p.read_bytes()).hexdigest()
runs=read(DEST/"runs.json");assert runs["complete"]
records=[read(DEST/f) for f in runs["runs"]];assert len(records)==12
isa=read(DEST/"isa/summary.json");assert isa["all_shapes_amx"]
assert {(x["cores"],x["rep"]) for x in records}=={(n,s) for n in (32,48,64,80) for s in (0,1,2)}
assert len({x["capture_sha256"] for x in records})==1
for x in records:
 assert x["complete"] and x["zero_workspace_growth"] and x["zero_pool_misses"]
 assert all(all(y[k] for k in ("graph_output_bitwise","state_bitwise","conv_state_bitwise")) for y in x["validation"].values())
 for rel,digest in x["native_sha256"].items():assert sha(ROOT/rel)==digest
 for name,digest in x["build_receipt"]["binaries"].items():assert sha(ROOT/".cache/experiment_build/core_worker_audit_20261204"/name)==digest
 for z in x["profiles"]:assert z["brgemm_calls_derived_from_consume"]==98304
for p in HERE.glob("*.py"):ast.parse(p.read_text())
rows=[]
for n in (32,48,64,80):
 rs=[x for x in records if x["cores"]==n];ps=[z for x in rs for z in x["profiles"]]
 hist=ps[0]["consume_call_histogram"];assert all(z["consume_call_histogram"]==hist for z in ps)
 per_load={}
 for arm in ("G","S3"):
  per_load[arm]=[statistics.median(z["scheduled_busy_cores"] for z in x["ordinary"] if z["variant"]==arm) for x in rs]
 compute=[statistics.median(z["phase_cpu_ms"]/z["max_worker_loop_ms"] for z in x["profiles"]) for x in rs]
 active=ps[0]["amx_calling_workers"];assert all(z["amx_calling_workers"]==active for z in ps)
 rows.append({"cores":n,"native_openmp_workers":n,"workers_executing_amx_brgemm":active,"workers_without_head_work":n-active,
  "chunks_per_worker":hist,"maximum_heads_per_team":2 if n<64 else 1,
  "ideal_task_balance":64/(n*(2 if n<64 else 1)),
  "brgemm_calls_per_forward":98304,
  "baseline_scheduled_busy_cores":statistics.median(per_load["G"]),
  "candidate_scheduled_busy_cores":statistics.median(per_load["S3"]),
  "candidate_scheduled_busy_cores_min":min(per_load["S3"]),"candidate_scheduled_busy_cores_max":max(per_load["S3"]),
  "profile_prepare_consume_cpu_over_max_loop":statistics.median(compute)})
summary={"complete":True,"rows":rows,"loads":12,"ordinary_core_calls":108,"profiled_core_calls":36,
 "isa":isa,"capture_sha256":records[0]["capture_sha256"],
 "scope":"Exact 16K B1/H32 C32/pv2/privateW8 recurrence replay. Counts validate native participation; CPU occupancy includes spin and is not AMX peak utilization.",
 "full_layer_model_amx_utilization_measured":False,"amx_busy_cycles_measured":False,
 "basis_commit":"6aafbaab84","own_source_sha256":{p.name:sha(p) for p in HERE.iterdir() if p.is_file()}}
(DEST/"summary.json").write_text(json.dumps(summary,indent=2)+"\n")
fields=list(rows[0])
with (DEST/"worker_counts.csv").open("w") as f:
 w=csv.DictWriter(f,fields);w.writeheader();w.writerows(rows)
lines=["# Vary 核数时，AMX 是否用满核数？","","**不是所有核数、所有阶段都用满。**固定B1/H32、C32/pv2/privateW8时，S3有64份value任务。线程池确实创建32/48/64/80个worker，但80核只有64个worker执行AMX矩阵计算；48核虽然都有任务，尾部工作量不均衡。","","## 直接证据","","核查以核数扫描提交6aafbaab84为基准，在同一AMX Docker执行。重放原16K捕获输入，每档三次独立进程，共108次普通core调用、36次profile调用。原测量native库SHA逐项相同，既有性能表不改；新的operand helper复用冻结graph的卷积和gate阶段，q/k/v保留原storage/stride。与原完整graph的输出、KDA state、conv state在G/S3和四档核数下逐位一致。","","原native的profile_prefill在实际OpenMP区域内部记录CPU、team/rank、prepare/consume调用数、线程CPU时间；每次都断言actual_workers等于线程预算。四档所有实际worker均绑定唯一物理核。","","|核数预算|实际OpenMP worker|执行AMX BRGEMM的worker|没有head消费任务的worker|每worker的chunk工作量|最忙team的head数|理想任务均衡率|","|---:|---:|---:|---:|---|---:|---:|"]
for z in rows:
 hist=", ".join(f"{count}个worker×{chunk} chunks" for chunk,count in sorted(z["chunks_per_worker"].items(),key=lambda x:int(x[0])))
 lines.append(f'|{z["cores"]}|{z["native_openmp_workers"]}|{z["workers_executing_amx_brgemm"]}|{z["workers_without_head_work"]}|{hist}|{z["maximum_heads_per_team"]}|{z["ideal_task_balance"]:.1%}|')
lines += ["","理想任务均衡率只依据等成本head数量计算，不是PMU实测利用率。48核时16个worker处理1024 chunks、32个worker处理512 chunks；先完成的32个worker等最忙的16个结束。80核时额外16个worker进入OpenMP区域，执行初始化/释放及同步，但没有consume调用。","","## 确认计算使用AMX","","每次consume固定有三次BF16 BRGEMM，形状(M,N,K)分别为(64,64,128)、(32,64,32)、(64,128,32)，后两次累加。每个16K forward共32768次consume，即98304次BRGEMM；四档全部重复的总数一致，改变的是分配方式。","","使用同一Torch CPUBlas BRGEMM后端，逐形状生成JIT，再在Docker里反汇编，三种实际kernel都含tdpbf16ps指令；原head库的consume路径逐次调用这三种形状。因此正consume次数对应的worker确实会执行AMX BF16计算。这里没有测退休指令计数或AMX busy cycles。JIT原始bin留服务器，名称、SHA和反汇编文本入库。","","## 为什么CPU使用率不能代表AMX用满","","普通native core的进程CPU时间除以墙钟，反映被调度运行的平均并发，包含OpenMP自旋、barrier等待及缓存停顿；80个线程忙不代表80个AMX单元在做矩阵乘法。下表只是CPU调度诊断，不作为新的加速比或AMX利用率。进程CPU时间还包含其他线程，CPU/wall时钟采样边界略有不同，短调用中比值可能略超过核数预算；任务核数以native内的实际调用记录为准。","","|预算|G平均忙核数|S3平均忙核数|S3跨进程范围|profile内prepare+consume CPU时间/最慢worker循环墙钟|","|---:|---:|---:|---:|---:|"]
for z in rows:lines.append(f'|{z["cores"]}|{z["baseline_scheduled_busy_cores"]:.2f}|{z["candidate_scheduled_busy_cores"]:.2f}|{z["candidate_scheduled_busy_cores_min"]:.2f}–{z["candidate_scheduled_busy_cores_max"]:.2f}|{z["profile_prepare_consume_cpu_over_max_loop"]:.2f}|')
lines += ["","最后一列包含AVX-512与AMX计算以及profile时钟开销，仅用于排除显式等待后观察工作集中度，不是AMX平均忙核数。","","即使32/64核所有worker都有AMX调用，整个loop也穿插AVX-512 preparation、三角求解、BF16 packing和state读写。不能据此说AMX执行单元全程100%饱和。当前容器perf_event_open返回EPERM，未直接测EXE.AMX_BUSY；本机Intel Xeon 6982P-C（family6/model173）的对应[Granite Rapids事件](https://github.com/intel/perfmon/blob/main/GNR/events/graniterapids_core.json)是event0xb7/umask0x02。没有更改容器权限或host设置。","","## Decode和完整layer/model的边界","","冻结decode.cpp中的FuseRow1使用AVX-512 rows<0,1>，没有CPUBlas BRGEMM或AMX tile计算。B1只有32个whole-head任务，32/48/64/80核预算下有任务的decode worker均最多32。额外核可参与完整layer/model其他算子，但不能算成decode recurrence的AMX利用率。","","完整layer/model的投影、MoE、norm各有自己的任务粒度。本轮直接验证selected KDA recurrence；没有宣称完整model所有AMX算子全程满核。80核model更快也不能单独证明AMX全程用满80核。","","核数扫描应写成physical core budget，并同时列出KDA active AMX workers：32/48/64/80预算对应32/48/64/64。64是此B1/pv2负载的任务覆盖拐点；更大batch、不同pv或不同head数会改变边界。","","[核数扫描报告](../../core_scaling_20261204/evidence/REPORT_CN.md) · [原始计数CSV](worker_counts.csv) · [核查JSON](summary.json) · [JIT记录](isa/summary.json)。"]
(DEST/"REPORT_CN.md").write_text("\n".join(lines)+"\n")
# Seal a small portable evidence package; keep large tensors, binaries and JIT dumps on server.
build=ROOT/".cache/experiment_build/core_worker_audit_20261204"
(DEST/"build_receipt.json").write_text(json.dumps(read(build/"receipt.json"),indent=2)+"\n")
files=[p for p in DEST.rglob("*") if p.is_file() and p.suffix!=".bin" and p.name!="evidence_manifest.json"]
(DEST/"evidence_manifest.json").write_text(json.dumps({str(p.relative_to(DEST)):sha(p) for p in files},indent=2)+"\n")
archive=build/"delivery.tar.gz";prefix=Path("research/kda_system/core_worker_audit_20261204")
with tarfile.open(archive,"w:gz") as t:
 for p in HERE.iterdir():
  if p.is_file() and p.name!="generated_inputs.cpp":t.add(p,arcname=str(prefix/p.name))
 t.add(build/"inputs.cpp",arcname=str(prefix/"generated_inputs.cpp"))
 for p in files+[DEST/"evidence_manifest.json"]:t.add(p,arcname=str(prefix/"evidence"/p.relative_to(DEST)))
receipt={"complete":True,"sha256":sha(archive),"bytes":archive.stat().st_size,"loads":12}
(build/"delivery_receipt.json").write_text(json.dumps(receipt,indent=2)+"\n")
print("WORKER_AUDIT_DELIVERY",json.dumps(receipt),flush=True)
