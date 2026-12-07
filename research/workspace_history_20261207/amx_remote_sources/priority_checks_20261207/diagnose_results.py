"""Complete evidence-based diagnoses after all priority serving studies. Docker only."""
from pathlib import Path
import csv,hashlib,json,math,statistics
assert Path("/.dockerenv").exists()
HERE=Path(__file__).resolve().parent;OUT=HERE/"evidence"
BASE=Path("/workspace/reports/kda_system/priority_checks_20261207")
def read(path):return json.loads(path.read_text())
def write(name,data):(OUT/name).write_text(json.dumps(data,indent=2)+"\n")
def csvfile(name,rows):
 assert rows
 with (OUT/name).open("w",newline="") as f:
  w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
def table(rows,keys):
 lines=["| "+" | ".join(label for key,label in keys)+" |","|"+"|".join("---" for _ in keys)+"|"]
 for row in rows:
  lines.append("| "+" | ".join(f"{row[key]:.4f}" if isinstance(row[key],float) else str(row[key]) for key,label in keys)+" |")
 return "\n".join(lines)
assert read(OUT/"all_priority_done.json")["complete"]
paired=read(OUT/"paired.json");check=read(OUT/"publication_check.json")
assert check["publication_accepted"]
adj=paired["studies"]["adjudication"];trend=paired["studies"]["prefill_trend"]
sc=paired["studies"]["decode_scaling"];prof=read(BASE/"prefill_profile_v1/profile.json")
pmu=read(OUT/"prefill_pmu.json");plan=read(OUT/"capped_plan.json")
def edge(data,L,a,c,metric="prefill_kernel_ms"):
 return next(r for r in data["rows"] if (r["length"],r["baseline"],r["candidate"],r["metric"])==(L,a,c,metric))
k=[edge(trend,L,"G","S3") for L in (8192,16384,32768)]
peak=max(r["paired_gm"] for r in k[:2])
fall=k[2]["paired_gm"]<.98*peak
norm=[]
for r in k:
 norm.append({"length":r["length"],"G_us_per_token":r["baseline_ms"]*1000/r["length"],
 "S3_us_per_token":r["candidate_ms"]*1000/r["length"],"direct_G_S3_gm":r["paired_gm"],
 "load_min":r["load_min"],"load_max":r["load_max"]})
phase=[]
for name in ("S1","S2","S3","Shared","T8"):
 for L in (1024,2048,4096,8192,16384,32768):
  r=next(r for r in prof["summary"] if (r["length"],r["variant"])==(L,name))
  p=next(r for r in pmu["summary"] if (r["length"],r["variant"])==(L,name))
  raw=[s for s in prof["rows"] if (s["length"],s["variant"])==(L,name)]
  critical=[max((w for w in s["worker_ms"] if w["consume_chunks"]>0),key=lambda w:w["loop_ms"]) for s in raw]
  phase.append({"length":L,"variant":name,"replay_us_per_token":r["unprofiled_ms"]*1000/L,
   **{"critical_"+key+"_us_per_token":statistics.median(w[key+"_ms"] for w in critical)*1000/L for key in ("prep","consume","wait","loop")},
   "active_workers":",".join(map(str,r["active_workers"])),
   "active_worker_prep_us_per_token":r["active_worker_prep_ms"]*1000/L,
   "active_worker_consume_us_per_token":r["active_worker_consume_ms"]*1000/L,
   "active_worker_wait_us_per_token":r["active_worker_wait_ms"]*1000/L,
   "profile_overhead_ratio":r["profile_overhead_ratio"],
   "aperf_mperf_ratio":p["active_aperf_mperf_ratio"],
   "cache_misses_per_token":p["cache_misses_per_token"],
   "instructions_per_token":p["instructions_per_token"],
   "counter_interval_ratio":p["mean_counter_native_interval_ratio"]})
csvfile("diagnostic_phase_normalized.csv",phase)
account=read(BASE/"prefill_trend_v2/model_components.json")
amd=[]
for L in (8192,16384,32768):
 r=next(r for r in account["summary"] if r["case"]==f"prefill{L}_G_S3")
 amd.append({"length":L,"baseline_20kda_share_pct":r["baseline_operator_share_pct"],
  "operator_saved_ms":r["operator_saved_ms"],"model_saved_ms":r["model_saved_ms"],
  "other_modules_delta_ms":r["other_modules_delta_ms"],
  "predicted_model_gm":r["amdahl_predicted_model_ratio"],"observed_model_gm":r["observed_model_ratio"]})
csvfile("diagnostic_model_accounting.csv",amd)
runtime=[]
if plan["triggered"]:
 for P in (32,48,64,80):
  root=BASE/f"runtime_p{P}_v1";r=read(root/"runtime_diagnostics.json")
  assert r["complete"] and r["diagnostic_only"] and read(root/"isolation/restored.json")["complete"]
  assert read(root/"msr_status.json")["complete"] and not read(root/"msr_status.json")["errors"]
  runtime.extend(r["summary"])
 csvfile("runtime_diagnostics.csv",runtime)
 write("runtime_diagnostics.json",{"complete":True,"diagnostic_only":True,"rows":runtime,
  "source_runs":[f"runtime_p{P}_v1" for P in (32,48,64,80)],
  "limits":"Runtime-only controls; no AVX/AMX arithmetic. Explicit persistent barriers, minimal static workshare and full-team-resize controls are different scopes; not the exact serving barrier cost."})
team_layout=[]
for name in ("S1","S2","S3","Shared","T8"):
 rs=[r for r in prof["rows"] if r["variant"]==name]
 counts={r["cross_cpu40_group_teams"] for r in rs};live={r["live_teams"] for r in rs}
 assert len(counts)==len(live)==1
 team_layout.append({"variant":name,"live_teams":next(iter(live)),
  "cross_cpu40_group_teams":next(iter(counts)),
  "scope":"Observed CPU mapping plus native profile team/rank (S3/T8) or frozen policy lane assignment (Shared/S1/S2); CPU/40 groups are not OS NUMA."})
csvfile("prefill_team_layout.csv",team_layout)
# Preserve coarse per-session hardware frequency data. Whole isolated sessions
# include model loading/warm-up, ACTIVE spinning and both B1/B4; not kernel-only.
freq=[]
for session in sc["sessions"]:
 root=BASE/session["run"];status=read(root/"msr_status.json")
 assert status["complete"] and not status["errors"]
 values=[]
 for line in (root/"msr_samples.jsonl").read_text().splitlines():
  rec=json.loads(line)
  active=[v for v in rec["values"] if v["cpu"] in status["cores"][:32] and v["mperf_delta"]>0]
  if active:
   values.append(sum(v["aperf_delta"] for v in active)/sum(v["mperf_delta"] for v in active))
 freq.append({"run":session["run"],"cores":len(status["cores"]),"samples":len(values),
  "prefix32_aperf_mperf_median":statistics.median(values),
  "prefix32_aperf_mperf_p10":sorted(values)[int(.1*(len(values)-1))],
  "prefix32_aperf_mperf_p90":sorted(values)[int(.9*(len(values)-1))],
  "scope":"Whole isolated session including loading, warmup, B1/B4 and ACTIVE spins; cannot attribute this statistic to recurrence-only."})
csvfile("decode_session_frequency.csv",freq)
lines=["# 优先实验的结果与问题诊断","",
 "本报告分析最新修正实现上的直接实测。保留所有请求与失败诊断；正式数据从三加载/三block聚合得到，A/A仅透明记录。完整EXP-1～5仍未完成。","",
 "## P64统一方案与Shared机制","",
 f"六长度同进程S3→Shared裁决支持继续保留S3作为P64统一方案：2K/4K直接kernel比例为{edge(adj,2048,'S3','Shared')['paired_gm']:.4f}×/{edge(adj,4096,'S3','Shared')['paired_gm']:.4f}×；16K/32K为{edge(adj,16384,'S3','Shared')['paired_gm']:.4f}×/{edge(adj,32768,'S3','Shared')['paired_gm']:.4f}×。短输入的退化不能用长输入优势覆盖。",
 "policy4在P64下每head两成员，各prepare四个chunk，各consume全部八chunk的64-row分片；准备和消费均用64个计算worker。每窗口一次per-head准备屏障，双槽允许相邻窗口重叠并安全复用。旧T8 scope0同样已有per-team屏障和双槽，还带head结束同步；不是naive global-barrier。所需8K/16K S3→T8已独立直接配对，见s3_t8.csv。",
 "Shared同时消除重复preparation算术与源输入读取。本轮不是只去读取的控制实验，不能把Shared的全部收益归因于DDR带宽。",
 table(team_layout,[("variant","实现"),("live_teams","有效head teams"),("cross_cpu40_group_teams","跨CPU/40组的teams")]),
 "S3/T8按实际CPU/40组及CPU号排序组队；P64下31/32组在同一CPU/40分组，只有边界1组跨组。Shared按交错tid直接分配相邻两lane，32/32组跨CPU/40分组。全体计算核集合和总体22/21/21分布一致，但head内成员布局不同；因此Shared相对S3既改变准备共享/同步，也改变组内布局。CPU/40组不是OS NUMA，也没有测得组间缓存访问延迟。没有完成同team布局的纯共享消融，不能把差额全部当作重复读取成本。","",
 "## 32K趋势与定位","",
 ("最新三长度直接G→S3结果仍有超过2%的32K回落。" if fall else "最新三长度直接G→S3结果没有超过2%的32K回落，旧异常不能继续当作当前结论。"),
 table(norm,[("length","L"),("G_us_per_token","G µs/token"),("S3_us_per_token","S3 µs/token"),("direct_G_S3_gm","直接G→S3 ×"),("load_min","load min"),("load_max","load max")])]
gchange=norm[2]["G_us_per_token"]/norm[1]["G_us_per_token"]-1
schange=norm[2]["S3_us_per_token"]/norm[1]["S3_us_per_token"]-1
lines += ["",f"16K→32K的绝对摊销诊断：G变化{gchange*100:+.2f}%，S3变化{schange*100:+.2f}%。这些是各长度绝对耗时的归一化，不能代替同进程直接配对收益，也不用于拼接其他消融边。",
 "下面两条直接边区分W窗口与value分片的变化；相邻边不能相乘替代G→S3：",
 table([{"length":L,"W1_W8":edge(trend,L,"S1","S2")["paired_gm"],
 "pv1_pv2":edge(trend,L,"S2","S3")["paired_gm"],
 "private_shared":edge(trend,L,"S3","Shared")["paired_gm"]} for L in (8192,16384,32768)],
 [("length","L"),("W1_W8","S1→S2 ×"),("pv1_pv2","S2→S3 ×"),("private_shared","S3→Shared ×")]),"",
 "各实现独立重放的prep/consume/wait按实际消费worker求平均，再除以token数，避免把S1/S2的32个空闲worker平均进去。以下相位均值不是墙钟关键路径，也不能跨worker相加：",
 table([r for r in phase if r["length"]>=8192],[("length","L"),("variant","实现"),("replay_us_per_token","无插桩 µs/token"),
 ("active_worker_prep_us_per_token","active prep µs/token"),("active_worker_consume_us_per_token","active consume µs/token"),
 ("active_worker_wait_us_per_token","active wait µs/token"),("profile_overhead_ratio","插桩/无插桩"),("aperf_mperf_ratio","APERF/MPERF")]),""]
phase_changes=[]
for name in ("S1","S2","S3","Shared","T8"):
 a=next(r for r in phase if (r["length"],r["variant"])==(16384,name))
 b=next(r for r in phase if (r["length"],r["variant"])==(32768,name))
 changes={"variant":name}
 for key in ("active_worker_prep_us_per_token","active_worker_consume_us_per_token","critical_prep_us_per_token","critical_consume_us_per_token","replay_us_per_token","aperf_mperf_ratio","cache_misses_per_token"):
  changes[key+"_change_pct"]=100*(b[key]/a[key]-1) if a[key]>0 else None
 phase_changes.append(changes)
lines += ["短输入S3/Shared的相位与开销如下（独立重放，非serving主收益）：",
 table([r for r in phase if r["length"]<=4096 and r["variant"] in ("S3","Shared")],
 [("length","L"),("variant","实现"),("replay_us_per_token","无插桩 µs/token"),
 ("active_worker_prep_us_per_token","active prep µs/token"),("active_worker_consume_us_per_token","active consume µs/token"),
 ("active_worker_wait_us_per_token","active wait µs/token"),("profile_overhead_ratio","插桩/无插桩")]),"",
 "diagnostic_phase_normalized.csv还提供每次profile中loop最慢worker的同一条prep/consume/wait序列，再按15次重复取中位数。它避免仅看全体均值而遗漏尾部worker，但仍是插桩循环墙钟，不能直接当作无插桩kernel分解。","",
 "16K/32K相位及硬件变化保存在diagnosis.json。解释限制：S1/S2/Shared按window插桩，S3/T8按chunk且包含线程CPU时钟；高插桩开销会改变缓存行为与线程配合。无插桩直接serving是性能结论的依据，相位计时只用于定位。","",
 "硬件计数采用实际消费worker，保留每个CPU的time_enabled/running和counter/native bracket比值。读计数RPC与ACTIVE等待进入硬件bracket，短调用尤其明显；cache_misses是通用事件计数，不能转换成DDR字节。本机IMC没有可验证读写event aliases，因此没有猜raw event，也没有测得DDR读写带宽。APERF/MPERF可观察频率变化，不能单凭它认定或排除热降频/AMX频档原因。",
 "32K每层一次preparation输入为Q256MiB+K256MiB+activated gate512MiB+beta4MiB=1028MiB。S3双成员重复这一份，Shared共享；V按value行分片不重复，norm gate属于公共输出阶段。1028MiB是逻辑输入量，不能称为实测DDR流量。当前W8仍逐chunk pack/decay/update state，不会把源state访问次数减少8倍，也不会形成八chunk合并GEMM。","",
 "## 模型层的收益对账","",
 table(amd,[("length","L"),("baseline_20kda_share_pct","基线20层KDA %"),("operator_saved_ms","KDA节省 ms"),
 ("model_saved_ms","model节省 ms"),("other_modules_delta_ms","其他模块差值 ms"),
 ("predicted_model_gm","Amdahl预测 ×"),("observed_model_gm","model实测 ×")]),
 "operator/model按同一case/load/pair先对账再汇总。其余模块差值=(model节省−operator节省)；它保留真实非KDA波动。层与模型的收益不等于kernel收益，模型包含投影、MoE和其他层。上述预测假设其他模块固定；预测与实测的差额不能冒称额外设计收益。","",
 "## Decode核数、任务数与同步",""]
ds=[r for r in sc["rows"] if r["metric"]=="decode_operator_ms"]
lines += [table(ds,[("cores","P"),("batch","B"),("baseline_ms","Base ms"),("candidate_ms","FuseRow1 ms"),
 ("paired_gm","直接Base→Fuse ×"),("block_min","block min"),("block_max","block max")]),
 "B1只有BH=32个whole-head任务，P>32不增加有效任务数，但全部P线程仍进入默认OpenMP区域。B4有128任务；32/48/64/80核的最大静态任务波数为4/3/2/2。64→80最大波数不变，因此不能预设B4必须单调加速。",
 "跨核比例来自同replicate block的不同加载进程；Base/FuseRow1的收益才是同进程A/C/A，二者口径明确区分。三个block的核数顺序交错，实际前32worker始终11/11/10，排除了旧的27/5/0排序漂移。",
 table([r for r in sc["scaling"] if r["metric"]=="decode_operator_ms"],
 [("cores","P"),("batch","B"),("variant","实现"),("vs32_gm","相对32核 ×"),("block_min","block min"),("block_max","block max")]),"",
 f"预注册稳定退化触发条件为B1 Fuse相对32核GM<0.98且三个block均<1；满足预算为{plan['selected_cores']}。"]
if plan["triggered"]:
 caps=[]
 for s in paired["studies"]["decode_capped"]:
  caps += [r for r in s["data"]["rows"] if r["metric"] in ("decode_operator_ms","layer1_ms")]
 lines += ["对应预算的三加载直接Fuse→Capped与B4控制如下：",
 table(caps,[("cores","P"),("batch","B"),("metric","指标"),("baseline_ms","默认 ms"),
 ("candidate_ms","裁剪 ms"),("paired_gm","直接 ×"),("load_min","load min"),("load_max","load max")]),
 "唯一native改动为mode2 num_threads(min(at::get_num_threads(),BH))；相同公共cache/buffer和算术。64次recurrent replay及真实生成token验收通过。",
 "建议采用的已验证预算与判断条件见publication_check.json/capped_decode；没有把独立cap收益乘进主Base/Fuse曲线，也没有覆盖冻结实现。裁剪减少了团队调度、同步以及可能的空转频率影响，直接对照量化的是这几个因素的合计效果。",
 "独立OpenMP控制测得：",table(runtime,[("cores","P"),("tasks","tasks"),("mode","模式"),
 ("default_us","默认 µs"),("capped_us","裁剪 µs"),("paired_median","配对 ×"),("max_aa_pct","max A/A %")]),
 "模式0为持久团队显式barrier（500次摊销，含极小fork/join摊销）；模式1为最小static parallel-for；模式2每次计时前恢复P团队，恢复动作在native timer外，观察团队大小切换。它们没有AVX/AMX递归计算，频率与serving热状态不同，不能把独立barrier微秒数直接从实际operator中相减。"]
else:
 lines += ["稳定退化触发条件未满足，未运行cap或runtime性能诊断。已有准备源码不是已验证优化；避免为已消失的问题生成新的原因叙述。"]
lines += ["", "decode_session_frequency.csv保留每会话前32核的硬件频率分布；其覆盖模型加载、预热、B1/B4混合与ACTIVE空转，不能冒称单独decode kernel频率。若裁剪对照有收益且任务数/拓扑保持一致，可确认缩小OpenMP团队有效；对精确同步与频率贡献的完全拆分仍需进一步专门实验。","",
 "## 尚未覆盖的论文需求","",
 "本轮完成六长度S3/Shared裁决、三长度五条直接消融、六长度独立阶段/PMU诊断、B1/B4四预算三block扫描、按触发条件的线程裁剪/运行时诊断及8K/16K S3/T8复核。",
 "尚未完成EXP-1 V7完整layer/core细分与张量物化/FLOPs核对；EXP-2完整六长度G→Final及非循环自然长文；EXP-3完整六长度所有边（G→S64、S64→S1等）；EXP-4五batch、冷缓存/细层分解；EXP-5 prefill四核预算曲线。没有把本轮优先结果标为全量论文实验完成。"]
(OUT/"DIAGNOSIS_CN.md").write_text("\n".join(lines)+"\n")
write("diagnosis.json",{"complete":True,"scope":"Priority studies and conditional causes only, full matrix incomplete",
 "source_sha256":hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),"prefill_32k_gt_2pct_drop":fall,
 "normalization":norm,"phase":phase,"phase_16k_32k_changes":phase_changes,
 "model_accounting":amd,"team_layout":team_layout,"decode_cap_trigger":plan,"runtime_diagnostics":runtime,
 "limitations":["No measured DRAM read/write bandwidth","Phase instrumentation scopes differ","PMU brackets include ACTIVE/RPC overhang",
 "Coarse decode frequency covers full mixed session","Cross-core scaling is same-block separate-process"]})
# Export the same seven metric contract for the additional cap/T8 controls too.
studies=[(name,d) for name,d in paired["studies"].items() if name!="decode_capped"]
studies += [(f"decode_capped_p{s['cores']}",s["data"]) for s in paired["studies"]["decode_capped"]]
seven=[];aa=[]
for name,data in studies:
 groups={}
 for r in data["rows"]:
  groups.setdefault((r.get("cores",64),r["case"]),{})[r["metric"]]=r
  aa.append({"study":name,**{k:r.get(k) for k in ("cores","case","metric","median_aa_pct","max_aa_pct","passed_pairs_5pct","passed_pairs_10pct","total_pairs","load_min","load_max","block_min","block_max")}})
 for (P,case),metrics in groups.items():
  decode=name.startswith("decode");first=next(iter(metrics.values()))
  for label,source,factor in (("kernel","prefill_kernel_ms",1),("layer","layer1_ms",63 if decode else 1),
   ("e2e_prefill","e2e_prefill_ms",1),("e2e_decode","e2e_decode_ms",1),("e2e_total","e2e_total_ms",1),
   ("model","model_forward_ms",1),("full_kda_operator","decode_operator_ms" if decode else "prefill_operator_ms",1)):
   r=metrics.get(source);note=""
   if decode and label=="kernel":note="N/A: recurrence-only decode not measured"
   if decode and label=="model":note="N/A: not a decode main metric"
   if not decode and label=="e2e_decode":note="0 DECODE; duration=0 and speedup=N/A"
   if decode and label=="layer":note="63 actual DECODE steps cumulative; initial EXTEND excluded"
   if decode and label=="full_kda_operator":note="Full operator mean per actual DECODE batch step"
   seven.append({"study":name,"cores":P,"case":case,"batch":first["batch"],"metric":label,
    "baseline_ms":r["baseline_ms"]*factor if r else (0 if not decode and label=="e2e_decode" else None),
    "candidate_ms":r["candidate_ms"]*factor if r else (0 if not decode and label=="e2e_decode" else None),
    "paired_gm":r["paired_gm"] if r else None,"note":note})
csvfile("seven_metrics.csv",seven);write("aa_summary.json",aa)
checks=[read(BASE/run/"publication_check.json") for run in ("adjudication_v3","prefill_trend_v2","s3_t8_v1")]
checks += [s["check"] for s in sc["sessions"]]
checks += [s["check"] for s in paired["studies"]["decode_capped"]]
assert all(c["complete"] and c["token_parity"] and c["prompt_sha256"] and c["numerical_nrms_pass"]
 and c["steady_workspace_growth"]==0 and c["pool_miss"]==0 for c in checks)
check["source_and_binary_sha256"]=[{"base":c["source_and_binary_sha256"],
 "balanced":c["balanced_head_owner_fix"]["native_receipt"],
 "capped":c["capped_decode_fix"]["native_receipt"],
 "t8":c["direct_t8_check"]["native_receipt"]} for c in checks]
check["sessions"]=[{k:c[k] for k in ("isolation","omp_env","host_idle_check","load_host_checks","worker_cpus_balanced")} for c in checks]
check["host_idle_check"]=[c["host_idle_check"] for c in checks]
check["omp_env"]=[c["omp_env"] for c in checks]
check["worker_cpus_balanced"]={"all_main_sessions_audited":True,"prefix32_domain_counts":[11,11,10],
 "budgets":{str(P):{"worker_cpu_order":[[list(range(8,40)),list(range(48,80)),list(range(88,120))][i%3][i//3] for i in range(P)],
 "domain_counts":[sum(i%3==d for i in range(P)) for d in range(3)]} for P in (32,48,64,80)}}
valid_runs=["adjudication_v3","prefill_trend_v2","s3_t8_v1"]+[s["run"] for s in sc["sessions"]]+[f"decode_capped_p{s['cores']}_v1" for s in paired["studies"]["decode_capped"]]
sample_count=individual_requests=0
for run in valid_runs:
 for raw in (BASE/run).glob("load*/raw_samples.jsonl"):
  for line in raw.read_text().splitlines():
   rec=json.loads(line)
   if rec["phase"]=="main":sample_count+=1;individual_requests+=rec["job"].get("batch",1)
assert sample_count==check["main_requests"]
check["main_samples_unit"]="One generate call: single-request prefill or batch decode cohort; not count of individual request IDs."
check["individual_requests"]=individual_requests
check["aa_summary"]="aa_summary.json";check["full_matrix_complete"]=False
check["cause_analysis"]={"complete":True,"diagnostic_only":True,"report":"DIAGNOSIS_CN.md",
 "data":"diagnosis.json","runtime_diagnostics_performed":bool(runtime)}
write("publication_check.json",check)
report=(OUT/"REPORT_CN.md").read_text()
link=f"\n本轮主计时样本={sample_count}（prefill单请求/decode batch cohort），对应请求实例={individual_requests}；forward窗口按实际batch调用计数。\n"+"\n实质问题诊断、相位/硬件计数边界、模型收益对账与decode任务/同步分析见[DIAGNOSIS_CN.md](DIAGNOSIS_CN.md)。\n"
if link.strip() not in report:(OUT/"REPORT_CN.md").write_text(report+link)
write("cause_analysis_done.json",{"complete":True,"main_requests":check["main_requests"],
 "report_sha256":hashlib.sha256((OUT/"DIAGNOSIS_CN.md").read_bytes()).hexdigest()})
print("PRIORITY_CAUSE_ANALYSIS_COMPLETE",check["main_requests"],fall,plan["selected_cores"],flush=True)
