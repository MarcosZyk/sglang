"""Paired seven-metric analysis of this campaign only. Docker only."""
from pathlib import Path
import csv,datetime,hashlib,json,math,statistics
assert Path("/.dockerenv").exists()
ROOT=Path("/workspace");HERE=Path(__file__).resolve().parent
OUT=ROOT/"reports/kda_system/three_step_ablation_20261202"
METRICS=("prefill_kernel_ms","prefill_layer_ms","e2e_prefill_ms","decode_kernel_ms","decode_layer_ms","e2e_decode_ms","e2e_total_ms")
LABELS=("prefill-kernel","prefill-KDA-layer","e2e-prefill","decode-kernel","decode-KDA-layer","e2e-decode","e2e-total")
AUX=("prefill_gate_plus_core_ms","prefill_graph_wall_ms")
med=statistics.median
gm=lambda xs:math.exp(statistics.mean(math.log(x) for x in xs))
statuses=[json.loads(p.read_text())|{"_dir":str(p.parent)} for p in sorted((OUT/"serving").glob("*/status.json"))]
assert len(statuses)==3 and {s["seed"] for s in statuses}=={0,1,2}
assert all(s["complete"] and s["amx_output_parity"] and all(s["output_parity_by_variant"].values()) for s in statuses)
outputs=[r["output_ids"] for s in statuses for r in s["rows"]]
amx_outputs=[r["output_ids"] for s in statuses for r in s["rows"] if r["variant"]!="G"]
assert all(x==amx_outputs[0] for x in amx_outputs)
cross_ids=all(x==outputs[0] for x in outputs)
pairs=("G->S1","S1->S2","S2->S3","G->S3")
all_pairs={k:[] for k in pairs}
for s in statuses:
 rows={r["arm"]:r for r in s["rows"]};by={}
 for pair in s["pairs"]:
  key=pair["baseline"]+"->"+pair["candidate"]
  samples=[rows[a]["metrics"]|rows[a]["auxiliary_ms"] for a in pair["arms"]]
  entry={m:{"baseline_ms":(samples[0][m]+samples[2][m])/2,
   "candidate_ms":samples[1][m],"speedup":((samples[0][m]+samples[2][m])/2)/samples[1][m],
   "aa":abs(samples[0][m]-samples[2][m])/((samples[0][m]+samples[2][m])/2)} for m in METRICS+AUX}
  by.setdefault(key,[]).append(entry)
 for key,rr in by.items():
  assert len(rr)==3
  values={m:{"baseline_ms":med(x[m]["baseline_ms"] for x in rr),
   "candidate_ms":med(x[m]["candidate_ms"] for x in rr),
   "speedup":med(x[m]["speedup"] for x in rr),
   "aa_max":max(x[m]["aa"] for x in rr)} for m in METRICS+AUX}
  all_pairs[key].append({"seed":s["seed"],"values":values,"rounds":rr})
def aggregate(pp,metrics):
 return {m:{"baseline_ms":med(p["values"][m]["baseline_ms"] for p in pp),
  "candidate_ms":med(p["values"][m]["candidate_ms"] for p in pp),
  "speedup_gm":gm(p["values"][m]["speedup"] for p in pp),
  "process_range":[min(p["values"][m]["speedup"] for p in pp),max(p["values"][m]["speedup"] for p in pp)],
  "process_speedups":[p["values"][m]["speedup"] for p in pp],
  "aa_max":max(p["values"][m]["aa_max"] for p in pp),
  "aa_median":med(x[m]["aa"] for p in pp for x in p["rounds"]),
  "aa_5pct_pass":max(p["values"][m]["aa_max"] for p in pp)<=.05,
  "candidate_requests":sum(len(p["rounds"]) for p in pp),
  "baseline_requests":2*sum(len(p["rounds"]) for p in pp)} for m in metrics}
summary={key:aggregate(pp,METRICS+AUX) for key,pp in all_pairs.items()}
replays=[json.loads((OUT/f"replay_seed{s}.json").read_text()) for s in (31,32,33)]
assert all(s["complete"] and s["growth_before"]==s["growth_after"] for s in replays)
replay_pairs={}
for s in replays:
 by={}
 for row in s["rows"]:by.setdefault(row["baseline"]+"->"+row["candidate"],[]).append(row)
 for key,rr in by.items():
  v={"wall_ms":{"baseline_ms":med(r["baseline_ms"] for r in rr),
   "candidate_ms":med(r["candidate_ms"] for r in rr),"speedup":med(r["speedup"] for r in rr),
   "aa_max":max(r["aa"] for r in rr)}}
  replay_pairs.setdefault(key,[]).append({"seed":s["seed"],"values":v,
   "rounds":[{"wall_ms":r} for r in rr]})
replay_summary={k:aggregate(pp,("wall_ms",))["wall_ms"] for k,pp in replay_pairs.items()}
for v in replay_summary.values():
 v["candidate_bursts"]=v.pop("candidate_requests");v["baseline_bursts"]=v.pop("baseline_requests");v["core_calls_per_burst"]=3
assert all(s["source_sha256"]==statuses[0]["source_sha256"] and s["graph_receipt"]==statuses[0]["graph_receipt"] for s in statuses)
inspect=json.loads((OUT/"container_inspect.json").read_text())[0]
assert inspect["Image"]==statuses[0]["image_digest"]
sha=lambda p:hashlib.sha256(Path(p).read_bytes()).hexdigest()
dependencies={str(p.relative_to(ROOT)):sha(p) for p in [
 ROOT/".cache/torch_extensions/kda_gpu_port_v7_20261201/kda_gpu_port_v7.so",
 ROOT/".cache/torch_extensions/kda_cache_vecnorm_20261201/kda_cache_vecnorm.so",
 ROOT/".cache/torch_extensions/kda_head_reuse_20261202/kda_head_reuse_20261202.so",
 ROOT/".cache/torch_extensions/kda_state_io_cw_20261202/kda_state_io_cw_20261202.so",
 ROOT/"research/kda_system/cooperative_head_20261130/e2e/plugin/sitecustomize.py",
 ROOT/"research/kda_system/cooperative_head_20261130/e2e/runtime_coop.py",
 ROOT/"research/kda_system/gpu_graph_ab_v2_20261201/runtime_ab.py",
 ROOT/"research/kda_system/moe_workspace_20261129/runtime.py",
 ROOT/"research/kda_system/allocator_reuse_20261129/pool_plugin/pool_runtime.py"]}
result={"complete":True,"utc":datetime.datetime.now(datetime.timezone.utc).isoformat(),
 "scope":"A3B decoder layer1, B1 H32 D128, 64 physical workers, 8192 input/32 output; 2x4096 EXTEND and 31x1 DECODE",
 "pairs":summary,"raw_pair_summaries":all_pairs,"replay_pairs":replay_summary,
 "replay_processes":replay_pairs,
 "processes":[{"seed":s["seed"],"directory":s["_dir"],"main_requests":len(s["rows"]),
  "warmups":len(s["warmups"]),"source_sha256":s["source_sha256"],"affinity":s["launch_affinity"]} for s in statuses],
 "main_requests":len(outputs),"main_cross_algorithm_output_ids_identical":cross_ids,
 "main_amx_output_ids_identical":True,
 "graph_checks":replays[0]["graph_checks"],"core_checks":replays[0]["core_checks"],
 "steady_scratch_growths":[0,0],"model_revision":statuses[0]["model_revision"],
 "image_digest":statuses[0]["image_digest"],"graph_receipt":statuses[0]["graph_receipt"],
 "dependencies_sha256_collected_after_campaign":dependencies,"analyzer_sha256":sha(__file__),
 "aggregation":"mean of bracket baselines / candidate for each triplet, median of triplet ratios within each process, geometric mean across 3 loads; absolute ms independently median",
 "limitations":["Only B1/8192in/32out; no complete workload matrix GM",
 "G is GPU dataflow CPU port, not actual GPU latency",
 "G->S1 includes graph/microkernel replacement and C64->C32; matched C64 core control is supplementary",
 "S2 is ordered bounded-window batching without asynchronous preparation/consume overlap; W8 is a tested preset, not a proven global optimum",
 "W preserves per-chunk logical state accesses; no claim of measured DRAM traffic reduction",
 "No reserved CPUs; preserve max A/A and all clocks; results failing 5% gate are diagnostic",
 "Decode implementation fixed; measured decode variance is not prefill optimization benefit",
 "G vs AMX uses different BF16 arithmetic ordering; equal final token IDs do not prove identical intermediate tensors or MoE routing",
 "Seven metrics are selected layer and real B1 request boundaries; replay timings cannot substitute for serving metrics"]}
(OUT/"summary.json").write_text(json.dumps(result,ensure_ascii=False,indent=2)+"\n")
with (OUT/"seven_metrics.csv").open("w") as f:
 w=csv.writer(f);w.writerow(["contrast","metric","baseline_ms","candidate_ms","paired_gm","process_low","process_high","aa_max","aa_median","aa_5pct_pass","candidate_n","baseline_n"])
 for key in pairs:
  for m,label in zip(METRICS,LABELS):
   v=summary[key][m];w.writerow([key,label,v["baseline_ms"],v["candidate_ms"],v["speedup_gm"],*v["process_range"],v["aa_max"],v["aa_median"],v["aa_5pct_pass"],v["candidate_requests"],v["baseline_requests"]])
lines=["# AMX KDA prefill 三步消融（2026-12-02）","",
"A3B decoder layer1；B1/H32/D128、64 物理 worker、8192 输入/32 输出，真实执行为 2×4096 EXTEND 与 31×1 DECODE。KDA-layer计时是整个decoder层inclusive forward，包含attention、残差/norm与MoE。下表来自本轮同一消融链的三次独立模型加载；加速比大于 1 表示变快。","",
"| 指标 | 第一步 G→S1 | 第二步 S1→S2 | 第三步 S2→S3 | 直接累计 G→S3 |",
"|---|---:|---:|---:|---:|"]
for m,label in zip(METRICS,LABELS):
 lines.append("| "+label+" | "+" | ".join(f"{summary[k][m]['speedup_gm']:.4f}×" for k in pairs)+" |")
lines += ["","G 是原 GPU 数据流的 CPU 移植，不能将此表写成实际 GPU→AMX 硬件加速。decode 全部固定为 kda_cache_vecnorm.reference/C32/mode2/tune447。","",
"prefill-kernel 最大 A/A："+ "；".join(f"{k} {summary[k]['prefill_kernel_ms']['aa_max']:.1%}" for k in pairs)+"。超过5%门槛的数字只用于诊断，不作为已认证收益。","",
"## 三步设计与消融范围","",
"| 阶段 | chunk C | 窗口 W | 每 head 的 value worker pv | 准备方式 | 改变的内容 |",
"|---|---:|---:|---:|---|---|",
"| G | 64 | 整调用 chunk 中间量 | GPU 数据流的 CPU 调度 | GPU-style intra | 物化三角变换 w/u/kg/Aqk，递推与 output 分阶段 |",
"| S1 | 32 | 1 | 1 | private | streaming：直接三角求解与即时 readout/state update；head 间并行 |",
"| S2 | 32 | 8 | 1 | private | 同 core，先准备一窗再连续消费，改善 state/scratch 的时间局部性 |",
"| S3 | 32 | 8 | 2 | private replicated | 同窗下按 V 切分为两个 R64 worker，各自更新不相交 state 部分 |","",
"第一步可描述为移除为 chunk 并行准备而物化的逆/变换及跨阶段中间结果，但 GPU 的 state 递推原本也沿 chunk 顺序执行；不能写成 GPU 递推本来完全并行、现在才改成串行。第一步主表含 C64→C32 与 AMX 微内核/实现变化，补充同 C64 对照用于排除全部收益来自 chunk 变小的解释；它仍不是只更换一条算法指令的纯 FLOPs 消融。","",
"第二步是有界窗口按阶段执行，当前 private 路径没有异步 prepare/consume 重叠。它保持每 chunk 的数学计算形状与逻辑 state 访问次数，让相邻消费之间少穿插准备工作；应表述为减少缓存干扰和低层级访问代价，不能表述为已经测得 state 的逻辑或 DRAM 字节数按 W 倍下降。pv1 下每 head FP32 state=64 KiB；C32 Prepared 约30.5 KiB/chunk，W8≈244 KiB，处于每核2 MiB L2容量内，容量本身不足以证明所有 operands 都常驻。","",
"第三步固定 C/W，只改变 pv1→pv2。B1/H32 在64-worker并行区中，从32个活跃head owner变为64个活跃value worker；分摊state/consume，但 preparation 由两个rank重复执行，value tile从128缩到64，每核FP32 state从64 KiB降为32 KiB。它的净效果包括并行利用率、微内核几何、缓存工作集和准备复制成本，不是理论上的无损二等分。","",
"## 实测对三步设计的支持","",
f"1. 第一步贡献最大：G→S1 core {summary['G->S1']['prefill_kernel_ms']['speedup_gm']:.4f}×，layer {summary['G->S1']['prefill_layer_ms']['speedup_gm']:.4f}×，端到端prefill {summary['G->S1']['e2e_prefill_ms']['speedup_gm']:.4f}×。同C64 core控制仍有 {replay_summary['G->S64']['speedup_gm']:.4f}×，说明收益不能全部由C64→C32解释；控制仍包含AMX实现/微内核差异。",
f"2. 单核窗口化增量较小：core {summary['S1->S2']['prefill_kernel_ms']['speedup_gm']:.4f}×，layer {summary['S1->S2']['prefill_layer_ms']['speedup_gm']:.4f}×，端到端prefill {summary['S1->S2']['e2e_prefill_ms']['speedup_gm']:.4f}×。本轮支持连续消费的局部改善，不能把它扩展为所有C/W或全模型总请求的稳定收益。",
f"3. 固定W8再做value并行，core {summary['S2->S3']['prefill_kernel_ms']['speedup_gm']:.4f}×，layer仅 {summary['S2->S3']['prefill_layer_ms']['speedup_gm']:.4f}×，端到端prefill {summary['S2->S3']['e2e_prefill_ms']['speedup_gm']:.4f}×，总请求 {summary['S2->S3']['e2e_total_ms']['speedup_gm']:.4f}×（进程范围 {summary['S2->S3']['e2e_total_ms']['process_range'][0]:.4f}–{summary['S2->S3']['e2e_total_ms']['process_range'][1]:.4f}×）。消费并行不是整个head工作减半；准备复制、较窄计算几何与其它模型工作共同限制净收益。本轮尚没有value并行的稳定总请求加速证据。",
f"4. 最终版本直接对G：core {summary['G->S3']['prefill_kernel_ms']['speedup_gm']:.4f}×，端到端prefill {summary['G->S3']['e2e_prefill_ms']['speedup_gm']:.4f}×，总请求 {summary['G->S3']['e2e_total_ms']['speedup_gm']:.4f}×。这是直接夹测的累计对照，独立展示，不由三步增量乘积替代。所有结论均受上述A/A与单负载范围限制。","",
"## 同轮七指标绝对时钟与波动","",
"每个对照有9个候选与18个夹测baseline请求（3次加载×3轮）。先按每个 A/B/A triplet 计算 baseline均值/候选，再取进程内3轮比值的中位，最后取3进程几何平均。绝对毫秒独立取中位，因此不要求相除得到 GM。每个B1请求就是cohort，原始请求内E2E total=TTFT+decode严格可加。"]
for key in pairs:
 lines += ["",f"### {key}","",
 "| 指标 | baseline ms | candidate ms | 配对 GM | 三进程范围 | 最大 A/A | 中位 A/A | 5%门槛 |",
 "|---|---:|---:|---:|---|---:|---:|---|"]
 for m,label in zip(METRICS,LABELS):
  v=summary[key][m];lo,hi=v["process_range"]
  lines.append(f"| {label} | {v['baseline_ms']:.3f} | {v['candidate_ms']:.3f} | {v['speedup_gm']:.4f}× | {lo:.4f}–{hi:.4f}× | {v['aa_max']:.1%} | {v['aa_median']:.1%} | {'通过' if v['aa_5pct_pass'] else '未通过'} |")
lines += ["","## 第一步的 C64 算法控制（独立捕获输入回放）","",
"此处仅为同一真实 layer1 输入的4096-token core API墙钟，GPU prefix在计时外预计算，与serving recurrence边界一致；不可替代主表七指标。三次独立进程，每组8轮，每个arm取3次API调用中位并保留全部原始调用。","",
"| 对照 | baseline ms | candidate ms | 配对 GM | 进程范围 | 最大 A/A |",
"|---|---:|---:|---:|---|---:|"]
for key in ("G->S64","S64->S1","G->S1","S1->S2","S2->S3","G->S3"):
 v=replay_summary[key];lo,hi=v["process_range"]
 lines.append(f"| {key} | {v['baseline_ms']:.3f} | {v['candidate_ms']:.3f} | {v['speedup_gm']:.4f}× | {lo:.4f}–{hi:.4f}× | {v['aa_max']:.1%} |")
lines += ["","S64使用同一修正后的streaming/window框架的C64/pv1/W1实例，其输出/state与同C64串行reference逐位一致。不同C保留不同BF16量化边界。","",
"## 补充 gate 与完整 graph 边界","",
"G 的 chunk-local gate prefix cumsum位于gate_beta阶段，七指标prefill-kernel不含该阶段；以下gate+core是两阶段时钟之和。完整graph为同一选定层graph调用墙钟，仍不含输入/输出projection及MoE。","",
"| 对照 | gate+core baseline→candidate ms / GM | graph wall baseline→candidate ms / GM |",
"|---|---|---|"]
for key in pairs:
 a=summary[key][AUX[0]];b=summary[key][AUX[1]]
 lines.append(f"| {key} | {a['baseline_ms']:.3f}→{a['candidate_ms']:.3f} / {a['speedup_gm']:.4f}× | {b['baseline_ms']:.3f}→{b['candidate_ms']:.3f} / {b['speedup_gm']:.4f}× |")
lines += ["","## 验证、限制与复现","",
f"- 本轮主请求 {len(outputs)} 个，预热 {sum(len(s['warmups']) for s in statuses)} 个；S1/S2/S3的主请求output IDs跨加载全部一致，G与AMX全部主请求output IDs {'一致' if cross_ids else '存在差异，跨算法E2E只能视为实现对照，decode输入轨迹也会不同'}。",
f"- 完整graph有 {len(replays[0]['graph_checks'])} 条记录，涵盖小/尾chunk、ragged、安全gate、4096/8192输入、B1/B2 decode。G prefill与原GPU-flow CPU graph逐位一致；S1/S2/S3与原AMX graph逐位一致；所有arm decode输出/conv/state逐位一致。",
"- 捕获输入S1/S2/S3输出/state逐位一致；G↔AMX按原验证NRMS<3%门槛核查，保留绝对误差和NRMS。窗口/多核不改变此输入的数值结果，跨算法不宣称逐位一致。",
"- 三个回放进程预热后交替arm的scratch计数新增均为0；workspace复用已固定在S1/S2/S3中。本研究不把调用级malloc/初始化变化混入W或pv对照。",
"- 原始serving/[每次加载]/status.json和layer_trace.jsonl保留逐请求output IDs、TTFT、decode、total、逐层/阶段时钟、实际执行几何；replay_seed*.json保留core逐调用/A/A/误差与扩容计数。",
"- G↔AMX改变BF16运算顺序；即使最终token IDs相同，也不证明中间hidden tensor或MoE routing逐位相同。跨算法E2E是完整实现对照，不能将其它算子的时延差异全部归给core。",
"- 使用Docker amx-a3b-bench，持有pipeline lock，暂停并由EXIT trap恢复amx-explore；保留现有CPU/kernel设置，64核亲和性不等于CPU隔离。",
"- 超过5%最大A/A的对照未通过正式收益门槛；本轮只有一个负载，不报告完整workload矩阵GM。W8是本轮候选preset，不宣称全负载全局最优。decode实现固定，不能把其波动算作prefill优化贡献。",
f"- 镜像 {result['image_digest']}；模型revision {result['model_revision']}；graph/候选/依赖SHA及命令/affinity见summary.json、build receipt、container_inspect.json与原始status。",
"- 全部构建、验证、性能测试、统计均在Docker。入口build.py、validate_replay.py、run_serving.py、run_campaign_host.sh、analyze.py。此次仅增加隔离研究入口。",
"","[summary.json](summary.json) · [seven_metrics.csv](seven_metrics.csv) · [serving原始数据](serving/)"]
(OUT/"REPORT_CN.md").write_text("\n".join(lines)+"\n")
print("THREE_STEP_ANALYSIS_COMPLETE",json.dumps({k:{m:v["speedup_gm"] for m,v in vs.items()} for k,vs in summary.items()}),flush=True)
