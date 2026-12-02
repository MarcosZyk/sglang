"""Docker-only aggregation, design narrative and publication-style diagnostic figures."""
from pathlib import Path
import csv,datetime,hashlib,json,math,platform,statistics
assert Path("/.dockerenv").exists()
HERE=Path(__file__).resolve().parent
OUT=Path("/workspace/reports/kda_system/state_io_cw_study_20261202")
ds=[json.loads((OUT/f"run_seed{s}.json").read_text()) for s in (31,32,33)]
med=statistics.median;gm=lambda xs:math.exp(statistics.mean(math.log(x) for x in xs))
def spread(xs):return {"median":med(xs),"process_range":[min(xs),max(xs)]}
def obs(row):
 rr=row["workers"];n=sum(x[9]+x[19] for x in rr)
 p=[sum(x[10+i]+x[20+i] for x in rr)*1000/n for i in range(9)]
 o={name+"_us":v for name,v in zip(ds[0]["phase_names"],p)}
 o.update(consume_us=sum(p),state_pack_decay_us=p[0]+p[7],state_share=(p[0]+p[7])/sum(p))
 for b in (0,1):
  nn=sum(x[9+b*10] for x in rr)
  if nn:
   tag=("first","inner")[b]
   o[tag+"_consume_us"]=sum(sum(x[10+b*10:19+b*10]) for x in rr)*1000/nn
   o[tag+"_state_pack_us"]=sum(x[10+b*10] for x in rr)*1000/nn
 return o
def aggregate(kind,C,W,mode=0):
 processes=[]
 for d in ds:
  rr=[obs(x) for x in d[kind] if (x["C"],x["W"],x["mode"])==(C,W,mode)]
  processes.append({key:med(x[key] for x in rr) for key in rr[0]})
 return {key:spread([x[key] for x in processes]) for key in processes[0]}
latency={};phases={};controls={};cross={}
for C in (16,32,64,128):
 for W in (1,2,4,8,16):
  name=f"C{C}W{W}";rr=[d["summary"][name] for d in ds]
  raw=[x for d in ds for x in d["windows"] if (x["C"],x["W"])==(C,W)]
  latency[name]={"C":C,"W":W,"core_ms":spread([x["wall_ms"] for x in rr]),
    "paired_speedup_gm":gm([x["speedup_gm"] for x in rr]),
    "speedup_process_range":[min(x["speedup_gm"] for x in rr),max(x["speedup_gm"] for x in rr)],
    "aa_max":max(x["aa_max"] for x in rr),"aa_median":med(x["aa_median"] for x in rr),
    "aa_over_5pct_count":sum(x["aa"]>.05 for x in raw),"pairs":len(raw),
    "prepared_bytes_worker":int(ds[0]["prepared_bytes"][str(C)])*W,"window_tokens":C*W}
  phases[name]=aggregate("profiles",C,W)
 for mode in (0,1,2):
  for W in (1,4,8):controls[f"C{C}W{W}M{mode}"]=aggregate("controls",C,W,mode) if C in (32,64) else {}
 pp=[]
 for d in ds:
  rr=[x for x in d["cross_C"] if x["C"]==C]
  pp.append(gm([x["speedup"] for x in rr]))
 cross[str(C)]={"paired_speedup_vs_C32W1_gm":gm(pp),"process_range":[min(pp),max(pp)],
  "aa_max":max(x["aa"] for d in ds for x in d["cross_C"] if x["C"]==C)}
traffic={}
S=4*64*128
for C in (16,32,64,128):
 traffic[str(C)]={"state_bytes_worker":S,"fp32_logical_bytes_chunk_min":5*S,
  "fp32_and_packed_logical_bytes_chunk_min":6*S,
  "fp32_logical_MiB_worker_4096":(4096//C)*5*S/(1<<20),
  "fp32_logical_MiB_all_workers_4096":64*(4096//C)*5*S/(1<<20),
  "prepared_bytes_chunk":int(ds[0]["prepared_bytes"][str(C)]),
  "prep_scratch_bytes":12*C*128+4*C*C,"row_scratch_bytes":2*128*64+16*C*64}
clock=json.loads((OUT/"clock_cost.json").read_text())
metadata={"utc":datetime.datetime.now(datetime.timezone.utc).isoformat(),
 "image_id":"sha256:803a155b27835721da96406a79bd12be027adb72eefacf7e2262a21239504503",
 "cpu_model":next(x.split(":",1)[1].strip() for x in Path("/proc/cpuinfo").read_text().splitlines() if x.startswith("model name")),
 "kernel":platform.release(),"trace_sha256":ds[0]["trace_sha256"],"build_receipt":ds[0]["receipt"],
 "source_commit":"N/A: remote source snapshot without .git; frozen source SHA256 retained",
 "sources":{p.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in HERE.glob("*") if p.is_file()},
 "raw_hashes":{p.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in OUT.glob("run_seed*.json")},
 "pmu":[d["pmu"] for d in ds],"clock_cost":clock}
checks={"bitwise_checks":sum(len(d["validations"]) for d in ds),
 "steady_scratch_growths":[d["steady_scratch_growths"] for d in ds]}
result={"metadata":metadata,"latency":latency,"cross_C":cross,"phases":phases,"controls":controls,
 "logical_traffic":traffic,"validation":checks,
 "scope":"C/W private blocking phase batching; captured 4096-token core replay, not asynchronous pipeline or full model serving",
 "limits":["All twenty main contrasts fail max A/A<=5% gate; no certified serving speedups",
 "phase sums are worker wall clocks and include observer overhead/preemption",
 "state_pack includes transpose/BF16 conversion; state_decay includes multiply; neither is pure I/O time",
 "outgoing GEMM includes state read/write and arithmetic; its entire time cannot be labeled state I/O",
 "logical bytes are minimum source-level operand passes, not L1/L2/LLC/DRAM counter bytes",
 "state warm/cold controls also perturb other cache contents; no exact causal gain fraction",
 "same-C reference and controls bitwise; different C has different BF16 boundaries"]}
(OUT/"summary.json").write_text(json.dumps(result,indent=2)+"\n")
with (OUT/"joint_latency.csv").open("w") as f:
 w=csv.writer(f);w.writerow(["C","W","core_ms_median","core_ms_process_min","core_ms_process_max","paired_speedup_gm","speedup_process_min","speedup_process_max","aa_max","prepared_KiB_worker","window_tokens"])
 for r in latency.values():
  w.writerow([r["C"],r["W"],r["core_ms"]["median"],*r["core_ms"]["process_range"],r["paired_speedup_gm"],*r["speedup_process_range"],r["aa_max"],r["prepared_bytes_worker"]/1024,r["window_tokens"]])
with (OUT/"consume_phases.csv").open("w") as f:
 w=csv.writer(f);w.writerow(["C","W","phase","us_per_worker_chunk_median","process_min","process_max"])
 for name,pp in phases.items():
  rr=latency[name]
  for key,val in pp.items():w.writerow([rr["C"],rr["W"],key,val["median"],*val["process_range"]])
get=lambda C,W,key:phases[f"C{C}W{W}"][key]["median"]
lines=["# State 维护成本与 C/W 联合延迟诊断（2026-12-02）","",
"本轮：A3B layer1 已采集的4096-token recurrence core 回放，B1/H32/D128，pv2/R64，64物理 workers，private preparation。全部编译、运行与数据分析均在 Docker。没有修改生产 include/routing。","",
"| 指标（项目合同顺序） | 本轮 |","|---|---|"]
for metric in ("prefill-kernel","prefill-KDA-layer","e2e-prefill","decode-kernel","decode-KDA-layer","e2e-decode","e2e-total"):
 lines.append(f"| {metric} | N/A：没有实际模型 serving forward / 请求 |")
lines+=["",
"本轮 main timer 是一次完整 recurrence-core API 调用，含 q/k normalization、prepare 和 consume、worker/caller 管理及输出处理；raw gate/beta 激活、投影、卷积、MLP、调度均在边界外。state reset 在 timer 外。不能把下文 core 回放时间改称 e2e latency。",
"",
"## 设计结论","",
"窗口 W 保留每个 chunk 的 state 打包、衰减和更新次数。它改变准备/消费访问的交错顺序，改善相邻消费的时间局部性，可能减少缓存层级间的重复搬运与恢复成本。应写“减少 preparation 干扰造成的 state/scratch 缓存访问代价”，而不是“把 W 次 state I/O 合为一次”或“减少每 chunk 的 state 读写次数”。",
"",
"C32/R64 的显式 state 打包与衰减约占消费阶段27.7%，并且 state 打包对 cache conditioning 敏感；这支持将 state 维护作为设计动机。预热 state 后 W1/W8 的打包差距消失，完整消费差距仍在，因此不能把窗口收益全部归因于 state。",
"",
"C 和 W 不是独立参数：C 增大降低每 token 的固定 state 扫描次数，也增加 preparation/solve/readout 二次工作；同一 W 的 prepared footprint 随 C 与 C² 增长。本轮 W8 夹测 GM 在 C16/C32/C64/C128 分别约1.114/1.088/1.015/0.991×。各格 A/A 最大值超5%门槛，仅作为诊断趋势，不是认证收益。",
"",
"## 1. State 相关耗时占比","",
"以下观察器在真实 prepare→consume 顺序中逐步骤计时，不是将上一轮独立热缓存 primitive 时间相加。每个 case 每进程4次独立 profile、3个新进程。单位 µs / worker / chunk；占比在每次观察器内计算后汇总。列中的独立中位数不要求严格相加。",
"",
"| C / W1 | state pack | state decay | pack+decay | 完整消费 | pack+decay 占比 | 占比进程范围 |",
"|---:|---:|---:|---:|---:|---:|---|"]
for C in (16,32,64,128):
 pp=phases[f"C{C}W1"];lo,hi=pp["state_share"]["process_range"]
 lines.append(f"| {C} | {get(C,1,'state_pack_us'):.2f} | {get(C,1,'state_decay_us'):.2f} | {get(C,1,'state_pack_decay_us'):.2f} | {get(C,1,'consume_us'):.2f} | {get(C,1,'state_share'):.1%} | {lo:.1%}–{hi:.1%} |")
lines+=["",
"state_pack 包括 FP32→BF16 转换和 transpose；state_decay 包括 FP32 乘法和读写。这里测到的是显式 state 维护算子成本，不能称为纯 I/O 时间。outgoing GEMM 还包含 state 累加读写，但也包含矩阵计算，不能将它整段计时再全部归为 I/O。",
"",
"## 2. 窗口中第一次消费与后续消费","",
"同一次 C32/W8 profile 按窗口位置区分，first 是每个窗口第一个 chunk，inner 是其余7个 chunk。所有 chunk 的 C/R、计算次数和数值语义相同。",
"",
"| C32/W8 | state pack µs/chunk | 完整消费 µs/chunk |",
"|---|---:|---:|",
f"| first | {get(32,8,'first_state_pack_us'):.2f} | {get(32,8,'first_consume_us'):.2f} |",
f"| inner | {get(32,8,'inner_state_pack_us'):.2f} | {get(32,8,'inner_consume_us'):.2f} |",
"",
"窗口首块更慢、后续连续块更快，支持“降低昂贵准备→消费边界所占比例”的叙述。W8 的首块甚至可能比 W1 更慢，因为第一份 prepared 数据等待更久。不能假设每个 chunk 都因 W 增大而加速。",
"",
"## 3. State 缓存干预实验","",
"C32；每进程每项4次随机顺序的 profile。正常为mode0；mode2 在每次消费前完整读取 FP32 state；mode1 用 clflush + mfence 将 state cache lines 驱逐。干预在消费分步 timer 外；完整 API wall time包含干预，因此控制组不是可部署的加速方案。全部控制组输出/state逐bit一致。",
"",
"| State 条件 | W1 pack µs | W8 pack µs | W1 消费 µs | W8 消费 µs |",
"|---|---:|---:|---:|---:|"]
for label,mode in (("正常",0),("预读 state",2),("强制 cache-cold",1)):
 a=controls[f"C32W1M{mode}"];b=controls[f"C32W8M{mode}"]
 lines.append(f"| {label} | {a['state_pack_us']['median']:.2f} | {b['state_pack_us']['median']:.2f} | {a['consume_us']['median']:.2f} | {b['consume_us']['median']:.2f} |")
lines+=["",
"预读 state 后，W1/W8 pack 都接近1.55µs，正常条件下的 pack 差距消失；强制冷 state 后，pack 增至6–8µs，原有 W8 消费优势也没有保留。证据说明 state cache residency 是影响消费效率的因素，但预读/驱逐也改变其它 operands 的缓存状态，不能从两个差值计算一个精确的“state 贡献百分比”。预读后剩余消费差距表明 state 输入读取并非全部机制。",
"",
"PMU perf_event_open 在三个进程均返回EPERM（errno1），即使容器所见 perf_event_paranoid=-1。未更改宿主权限或内核参数，因此没有实测 L1/L2/LLC/DRAM 流量，不能给出“DRAM I/O下降x%”的结论。",
"",
"## 4. 逻辑 state 访问量：C 能减少，W 保留","",
"R64/D128 的 FP32 state S=32KiB。按最小 source-level operands 模型，每 chunk 至少：pack读S；decay读S+写S；outgoing累加读S+写S，合计5S=160KiB FP32逻辑字节。packed BF16 state 写S/2、incoming读S/2，再增加S，state相关最低合计6S=192KiB/chunk。实际 backend 可能有更多访问；这些是逻辑字节，不是 cache/DRAM counter 字节。",
"",
"| C | 4096 tokens 的 chunk 数 | 每worker FP32逻辑访问 MiB | 64 workers合计 MiB |",
"|---:|---:|---:|---:|"]
for C in (16,32,64,128):
 t=traffic[str(C)];lines.append(f"| {C} | {4096//C} | {t['fp32_logical_MiB_worker_4096']:.0f} | {t['fp32_logical_MiB_all_workers_4096']:.0f} |")
lines+=["",
"同一 C 下所有 W 的上表完全相同。C32→C64 将这些固定 state 访问次数减半；W1→W8 保留次数，只改变它们在缓存层级上的代价。",
"",
"## 5. 完整 core 的 C×W 联合延迟","",
"无阶段插桩 main timer；每进程每格8组 baseline(W1)/candidate/baseline 夹测，每个位置是3次API调用的中位数；3个新进程。表为每格跨进程中位数，单位ms。A/A及每次raw burst完整保留。",
"",
"| C | W1 | W2 | W4 | W8 | W16 |",
"|---:|---:|---:|---:|---:|---:|"]
for C in (16,32,64,128):
 vals=" | ".join(f"{latency[f'C{C}W{W}']['core_ms']['median']:.3f}" for W in (1,2,4,8,16))
 lines.append(f"| {C} | {vals} |")
lines+=["",
"以下比值由同一 C 的夹测配对汇总得到，不是上表独立中位数相除。先每个进程取配对比值GM，再跨进程取GM。",
"",
"| C | W1→W8 GM | 进程范围 | A/A最大 |",
"|---:|---:|---|---:|"]
for C in (16,32,64,128):
 r=latency[f"C{C}W8"];lo,hi=r["speedup_process_range"]
 lines.append(f"| {C} | {r['paired_speedup_gm']:.3f}× | {lo:.3f}–{hi:.3f}× | {r['aa_max']:.1%} |")
lines+=["",
"全部20个main contrasts的跨进程最大A/A超过5%门槛。绝对时间在进程间也有明显变化，不能认证精确最优点。诊断上C16/C32有窗口收益迹象，C64收益接近噪声，C128基本没有；在此实现/负载下不支持靠大C+大W持续降低latency。",
"",
"## 6. C 与 W 的缓存耦合","",
"每份 Prepared 的物理大小：P(C)=6CD+6C²+4D bytes，D128。private buffer = W×P(C)。实机L1D48KiB，L2 2MiB/core。不能只看 CW tokens，还要看 C² 项及额外 scratch。",
"",
"| C | P(C) KiB | W8 buffer KiB | W16 buffer KiB | 固定256tokens所需W | 此时buffer KiB |",
"|---:|---:|---:|---:|---:|---:|"]
for C in (16,32,64,128):
 b=traffic[str(C)]["prepared_bytes_chunk"]/1024
 lines.append(f"| {C} | {b:.1f} | {8*b:.1f} | {16*b:.1f} | {256//C} | {256//C*b:.1f} |")
lines+=["",
"C128/W16 单prepared buffer已约3.01MiB，超过L2；C128/W8约1.50MiB，再加PrepWork256KiB、RowWork144KiB、state32KiB约1.92MiB，尚未计入输入/输出与其它工作。C32/W8同样这些区合计约376KiB。即使 CW=256 固定，prepared buffer也随C增大，所以C/W必须联合调优。",
"",
"## 7. 联合 latency 模型与适用边界","",
"当前 private 实现是 prepare一窗→consume一窗，在同一worker上顺序执行。它提供phase batching，没有异步生产/消费重叠。对固定L、R、D，可用局部近似：",
"",
"```text",
"Tcore ≈ Tlaunch + L·[ b + a/C + d·C + r(C,W)/(C·W) + e(C,W) ] + Tsync",
"```",
"",
"a/C 表示state固定扫描与每chunk固定开销；dC表示prep/solve/readout的二次工作；r/(CW)表示每窗口昂贵边界被摊薄；e(C,W)表示缓存/布局/backend blocking带来的其它代价。private没有每窗口team barrier；shared preparation额外有大约ceil(L/(CW))次窗口barrier，Tsync另计。r和e并非常数，模型不能拿一个C点的收益外推所有C/W。",
"",
"若仅将状态恢复代价r视为常数，W1→W的潜在绝对节省约(L/C)·r·(1−1/W)：C增大使它按1/C缩小。与此同时二次计算增大、prepared footprint变大，相对窗口收益通常更小。但C也会改变r和GEMM blocking，因此不存在严格单调保证；本轮数据支持下降趋势。",
"",
"完整模型延迟还包含其它layer/operator与调度：应再加这些耗时。本轮没有测它们，不报告E2E收益。若未来实现真正异步流水线，稳态每窗口时间才可能接近max(Tprep_window,Tconsume_window)，还要加启动、排空、同步及缓存竞争；当前数据不能用来宣称已经获得这种重叠收益。",
"",
"## 8. 复现与验证","",
f"验证共{checks['bitwise_checks']}组：每C的generic frozen window reference与各W在33/257/4096tokens上逐bit一致；C32额外对已交付修正版；profile/cache controls结果一致。不同C保留不同BF16 chunk边界，没有声称跨C bitwise相同。三个进程四种C稳态scratch增长均为0。",
"",
f"计时校准：单CPU8 steady_clock+mark bookkeeping约{clock['clock_tick_ns_median']:.2f}ns/tick；9个phase约10个clock读取，名义约{clock['clock_tick_ns_median']*10:.0f}ns/chunk。没有从phase数据中做扣减。它不涵盖多核preemption或所有observer扰动，因此phase比例仍是诊断估计。",
"",
"计时时持有reports/servegen_evaluation/.pipeline.lock并暂停amx-explore，结束后已恢复。没有修改host CPU/kernel设置，affinity不预留host核心。",
"",
"代码：research/kda_system/state_io_cw_study_20261202/build.py、bench.py、analyze.py、clock_cost.cpp。运行前应持有共享锁、暂停其它研究容器并用trap恢复。",
"",
"```sh",
"sudo -n docker exec -e LD_PRELOAD= -u 1458538:495 -w /workspace amx-a3b-bench python research/kda_system/state_io_cw_study_20261202/build.py",
"# 三个新进程：--seed 31 / 32 / 33",
"sudo -n docker exec -e LD_PRELOAD= -u 1458538:495 -w /workspace amx-a3b-bench python research/kda_system/state_io_cw_study_20261202/bench.py --seed 31",
"```",
"",
"完整源码/二进制/helper/trace/image SHA256、CPU、PMU拒绝记录、每次API调用、A/A、worker phase clocks和cache controls见summary.json及run_seed*.json。joint_latency.csv和consume_phases.csv可用于后续绘图/复算。",
""]
(OUT/"REPORT_CN.md").write_text("\n".join(lines))
narrative=f"""# 可用于设计文档的窗口化消费叙述

当前消费对每个 chunk 维护 recurrent state：读取 FP32 state 并转换为 incoming GEMM 所需的 BF16布局，随后执行 state 衰减和 outgoing 累加。D128、每worker value宽度R64时，state为32KiB；每chunk最低FP32逻辑访问模型为160KiB，另有packed state访问。这些逻辑访问会由缓存层级服务，不能等同DRAM流量。

在已采集A3B layer1、4096tokens、64物理worker的Docker回放观察器中，C32/W1的state打包与衰减分别约{get(32,1,'state_pack_us'):.2f}µs和{get(32,1,'state_decay_us'):.2f}µs，合计约{get(32,1,'state_share'):.1%}的消费时间（进程范围{phases['C32W1']['state_share']['process_range'][0]:.1%}–{phases['C32W1']['state_share']['process_range'][1]:.1%}）。此成本包含转换/转置和乘法，不能称为纯I/O时间。

窗口化保持每chunk的state访问次数与计算形状，通过“准备W个chunk后连续消费”的顺序，减少preparation对相邻state更新与下一次读取之间的缓存干扰，改善state和消费scratch的时间局部性。同一C32/W8调用中，窗口首块消费约{get(32,8,'first_consume_us'):.2f}µs，后续块约{get(32,8,'inner_consume_us'):.2f}µs；预读state可消除W1/W8的state打包差距，但完整消费差距仍存在。数据支持state缓存驻留是消费效率的因素，尚不能将全部窗口收益归为state I/O或声称DRAM流量已减少。

C/W联合决定取舍：C增大按L/C减少固定state扫描次数，也增加prepare/solve/readout的二次工作；每窗口prepared footprint为W(6CD+6C²+4D)，使大C下大W更易产生缓存竞争。本轮W1→W8的core夹测GM在C16/C32/C64/C128约为1.114/1.088/1.015/0.991×，呈现窗口收益随C增大而下降的诊断趋势。各格A/A未通过5%门槛，不能将这些比值作为认证的serving收益或精确最优点。

当前实现采用同worker顺序phase batching，尚未重叠prepare与consume执行。未来真正异步流水线的吞吐模型应考虑两阶段取max、启动排空、同步及共享缓存竞争，不能直接沿用顺序窗口的收益结论。

数据与完整边界：REPORT_CN.md、summary.json、joint_latency.csv、consume_phases.csv、run_seed*.json。
"""
(OUT/"DESIGN_NARRATIVE_CN.md").write_text(narrative)
try:
 import matplotlib
 matplotlib.use("Agg")
 import matplotlib.pyplot as plt
 import numpy as np
 plt.rcParams.update({"font.size":10,"axes.spines.top":False,"axes.spines.right":False})
 Cs=[16,32,64,128];Ws=[2,4,8,16]
 fig,axs=plt.subplots(1,3,figsize=(14,4.8),layout="constrained")
 shares=np.array([get(C,1,"state_share")*100 for C in Cs])
 ranges=np.array([phases[f"C{C}W1"]["state_share"]["process_range"] for C in Cs])*100
 axs[0].bar(range(4),shares,color="#426cb4",width=.6)
 axs[0].errorbar(range(4),shares,yerr=np.array([shares-ranges[:,0],ranges[:,1]-shares]),fmt="none",ecolor="#222",capsize=4)
 axs[0].set_xticks(range(4),[str(C) for C in Cs]);axs[0].set_xlabel("Chunk tokens C (W=1)")
 axs[0].set_ylabel("Share of observed consume time (%)");axs[0].set_title("State pack + decay")
 for i,v in enumerate(shares):axs[0].text(i,v+1.8,f"{v:.1f}%",ha="center")
 tags=["first","inner"];values=[get(32,8,tag+"_consume_us") for tag in tags];packs=[get(32,8,tag+"_state_pack_us") for tag in tags]
 axs[1].bar(tags,packs,label="State pack",color="#426cb4")
 axs[1].bar(tags,np.array(values)-packs,bottom=packs,label="Other consume steps",color="#a9c1e4")
 axs[1].set_ylabel("Observed microseconds / worker / chunk");axs[1].set_title("Within one C32 / W8 window")
 for i,v in enumerate(values):axs[1].text(i,v+.3,f"{v:.2f}",ha="center")
 axs[1].legend(loc="upper right",fontsize=8)
 x=np.arange(3)
 for idx,W in enumerate((1,8)):
  vv=[controls[f"C32W{W}M{mode}"]["state_pack_us"]["median"] for mode in (0,2,1)]
  axs[2].bar(x+(-.18 if idx==0 else .18),vv,width=.36,label=f"W{W}",color=("#426cb4","#eb9455")[idx])
 axs[2].set_xticks(x,["Normal","State pre-read","State cache-cold"],rotation=12);axs[2].set_ylabel("State pack microseconds / chunk")
 axs[2].set_title("C32 state-cache interventions");axs[2].legend()
 fig.suptitle("KDA state maintenance and window locality: diagnostic core replay",fontsize=14)
 fig.supxlabel("3 processes; 4 observer calls/case/process. State transforms include computation. Controls exclude conditioning time.",fontsize=9)
 fig.savefig(OUT/"state_io_evidence.png",dpi=180);fig.savefig(OUT/"state_io_evidence.svg");plt.close(fig)
 fig,axs=plt.subplots(1,2,figsize=(12,4.5),layout="constrained")
 ms=np.array([[latency[f"C{C}W{W}"]["core_ms"]["median"] for W in (1,2,4,8,16)] for C in Cs])
 ratios=np.array([[latency[f"C{C}W{W}"]["paired_speedup_gm"] for W in Ws] for C in Cs])
 for ax,arr,title,labels,cmap,vmin,vmax in [(axs[0],ms,"Whole recurrence core latency (ms)",["1","2","4","8","16"],"YlOrRd",3,8.5),
  (axs[1],ratios,"Paired W1 / candidate ratio",["2","4","8","16"],"RdYlGn",.95,1.18)]:
  im=ax.imshow(arr,cmap=cmap,vmin=vmin,vmax=vmax,aspect="auto")
  ax.set_xticks(range(len(labels)),labels);ax.set_yticks(range(4),[str(C) for C in Cs]);ax.set_xlabel("Prepared window W");ax.set_ylabel("Chunk tokens C");ax.set_title(title)
  for i in range(arr.shape[0]):
   for j in range(arr.shape[1]):ax.text(j,i,f"{arr[i,j]:.3f}",ha="center",va="center",color="#111")
  fig.colorbar(im,ax=ax,shrink=.8)
 fig.suptitle("C/W interaction: A3B layer1 captured 4096-token core, R64, 64 workers",fontsize=12)
 fig.supxlabel("Diagnostic only: all main contrasts exceed the 5% max A/A gate. Cell medians do not define paired ratios.",fontsize=9)
 fig.savefig(OUT/"cw_latency.png",dpi=180);fig.savefig(OUT/"cw_latency.svg");plt.close(fig)
 print("FIGURES_WRITTEN",flush=True)
except ImportError as e:
 print("FIGURES_UNAVAILABLE",str(e),flush=True)
print("STATE_IO_REPORT_COMPLETE",json.dumps({"validation":checks,"clock":clock,"W8":[(C,latency[f'C{C}W8']['paired_speedup_gm']) for C in (16,32,64,128)]}),flush=True)
