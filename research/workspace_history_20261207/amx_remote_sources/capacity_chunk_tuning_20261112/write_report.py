"""Create the capacity experiment report from frozen measured evidence."""
from capacity_common import *
a=json.loads((O/"AGGREGATE_round03.json").read_text());assert a["complete"]
s=json.loads((O/"SCRATCH_SUMMARY.json").read_text());assert s["complete"]
lookup={(r["case"]["name"],r["candidate"]["id"]):r for r in a["results"]}
target=O/"REPORT.md";assert not target.exists()
lines=["# 基于 head、CPU capacity 与 chunk 的 KDA 调优验证","",
"本轮直接检验：改变 GPU-flow CPU port 的 chunk 长度，使 chunk×head 任务数接近核数，能否降低完整 KDA prefill 延迟。保留 full inverse、U/Z、状态快照、独立 state/readout、原有 small-grid 分支、通用矩阵转换/packing；没有加入 AMX architectural redesign。","",
"## 正式结果","",
"9个负载/核数组合，65个hardware-derived诊断候选；正式确认17个参数/负载对照，每个保留3个独立进程，共51个采纳观测。所有采纳观测通过5% A/A稳定性检查。失败对照的整个三进程cohort重新运行，原始数据全部保留。","",
"下表为完整KDA prefill operator的ms，包含normalization、decay、准备、state、readout、packing及输出初始化。延迟是三个process pair-medians的中位数；加速比取同进程直接比值，可能与表内中位延迟的商略有不同。C为chunk长度，V为state value tile宽度。","",
"| tokens / batch | head / 核 | 参数 | C64/V64对照 ms | 候选 ms | 对照/候选 |",
"|---|---:|---|---:|---:|---:|"]
for r in sorted(a["results"],key=lambda r:(r["case"]["cores"],r["case"]["name"],r["candidate"]["parameters"]["chunk"],r["candidate"]["parameters"]["state_tile"])):
    c=r["case"];p=r["candidate"]["parameters"]
    lines.append(f'| {"+".join(map(str,c["lengths"]))} | {c["heads"]}/{c["cores"]} | C{p["chunk"]}/V{p["state_tile"]} | {r["latency_ms"]["anchor"]["median"]:.4f} | {r["latency_ms"]["capacity"]["median"]:.4f} | {r["ratios"]["anchor_to_capacity"]["median"]:.4f}× |')
lines += ["","![capacity contrasts](figures/kda_capacity_confirmation_v2.png)","",
"长度1286/H32/P64时，C656把准备任务降至恰好64个，延迟却由4.844增至12.624ms。H8保留C64、把V64改为V16，将state任务16→64，延迟2.558→2.240ms，取得1.144×；该更强H8对照下，现有AMX redesign仍取得1.142×。短输入C48有约3.6%的小幅收益，C96的诊断收益未在正式实验稳定复现。","",
"## 硬件模型与分阶段耗时","",
"准备任务为 $J_p=H\\sum_b\\lceil L_b/C\\rceil$；state任务为 $J_s=BH(128/V)$，每个任务顺序遍历该请求的chunks。改变C不会增加state的独立性。AMX redesign的独立owner是request×head，改变C改变owner内部工作量。","",
"当前ATen/OpenMP grain0的静态分配规则是 $g=\\lceil J/P\\rceil$，获得任务的worker数为 $\\lceil J/g\\rceil$。96个任务、80核对应48个执行worker；相同96个任务、96核对应96个执行worker。这是从安装版本执行源码推导的任务分配数，不是utilization counter测量。","",
"令 $n=C/16$，full-inverse merge每chunk/head执行 $n(n-1)(n+4)/6$ 次16×16×16 FP32 block-dot；总工作为 $O(N_cHC^3)$。两个FP32 inverse scratch需要 $8C(C+16)$ bytes/执行worker。","",
"长度1286/H32/P64下，C64→C656：准备任务672→64，快照逻辑流量约42→4MiB，但full-inverse block-dot总数10752→787200，约73.2倍；inverse scratch从40KiB→3.36MiB/worker，超过本机2MiB L2。","",
"独立observer的诊断耗时：C64的diagonal + inter/inverse + recompute合计2.504ms；C656对应13.947ms。state阶段0.945→0.640ms。准备工作增长抵消了减少chunks的收益。small-grid分支会合并准备步骤，因此不能把这项阶段合计当作单独inverse计时。cache活跃数组为估计；没有测量cache-miss counter。","",
"## 临时缓冲生命周期控制","",
"支持层控制只让每worker复用inverse L/M scratch，计算、精度、stride、packing、每chunk零初始化都不变。三个新进程共33项bitwise source-copy检查通过。下面是独立诊断控制，不属于上述A/A-gated主比较。","",
"| tokens | C | 原分配 ms | 复用 ms | 原/复用 | 原minor faults | 复用minor faults |",
"|---:|---:|---:|---:|---:|---:|---:|"]
for r in s["results"]:
    x=r["arms"]
    lines.append(f'| {r["case"]["lengths"][0]} | {r["case"]["chunk"]} | {x["original"]["median_ms"]:.3f} | {x["reused"]["median_ms"]:.3f} | {r["original_to_reused"]["median"]:.3f}× | {x["original"]["median_minor_faults"]:.0f} | {x["reused"]["median_minor_faults"]:.0f} |')
large=next(x for x in s["results"] if x["case"]["chunk"]==3424);ratios=large["reused_over_anchor"]["process_values"]
lines += ["",
f'长C3424的复用收益三个进程均出现（{large["original_to_reused"]["min"]:.2f}–{large["original_to_reused"]["max"]:.2f}×）。复用后仍比同进程C64对照慢约{min(ratios):.0f}–{max(ratios):.0f}倍。C656没有重复inverse-allocation page-fault成本，却仍慢于C64；整个现象不能归因于allocator。', "",
"## 基线与边界","",
"参考是本项目对pinned SGLang GPU KDA的CPU port（GPU commit 297e54fd105e974cdf401e5b4d20253a22c16f90），已采用通用CPU矩阵接口及此前局部参数调优。它不是upstream SGLang CPU原生KDA。新主二进制仅扩大chunk guard到16对齐的范围，现有AMX redesign二进制未改变。","",
"候选共享output_tile128、dot_n64、inverse_padding16，普通chunk对照共享state_tile64；独立state-capacity对照改变state_tile。ServeGen提供长度几何，训练后的Kimi Linear 48B-A3B layer0捕获提供Q/K/V/g/beta，超过4096行时重复捕获行。H8是真实H32特征子集，属于head-count控制，不是另一完整生产模型。","",
"32/48/64/80/96核均匀绑定到用户提供的三个物理组。host CPU/kernel设置保持不变；pipeline lock、standby暂停与恢复、container/image/cpuset身份检查均保留。state reset与warmup在计时外，QKV投影、其他layer、模型serving不在本轮计时内。","",
"93项新chunk numerical/source-copy/observer检查通过，最大归一化RMS约0.003874。每项正式对照再次验证输出与提交state。所有冻结源、二进制、旧实验、失败cohort、旧论文收据均保留。","",
"## 证据入口","",
"- CONFIRMED_LATENCIES.csv：全部17个正式对照的ms和直接比值。",
"- AGGREGATE_round03.json：51个采纳观测、来源、A/A和数值验证。",
"- PILOT_LATENCIES.csv / PILOT_SUMMARY.json：65候选的八阶段wall/CPU诊断。",
"- CAPACITY_MODEL_AUDIT.json / ATen_ParallelOpenMP.snapshot.h：运行时分配规则及inverse工作量。",
"- SCRATCH_SUMMARY.json / scratch/：临时缓冲支持层控制与33个bitwise检查。",
"- DESIGN_PLAN.json：计时前冻结的硬件推导候选。",
"- confirm/、confirm_repeat01/、confirm_repeat02/：原始数据、失败记录、计划及环境恢复收据。",
"- research/kda_system/capacity_chunk_tuning_20261112/：构建、验证、运行及分析代码。",""]
target.write_text("\n".join(lines));print("CAPACITY REPORT",target,flush=True)
