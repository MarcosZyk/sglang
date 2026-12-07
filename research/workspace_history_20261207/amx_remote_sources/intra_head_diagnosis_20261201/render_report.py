"""Render the diagnosis from preserved Docker measurements."""
from pathlib import Path
import json
import statistics

assert Path("/.dockerenv").exists()
ROOT = Path("/workspace")
OUT = ROOT / "reports/kda_system/intra_head_diagnosis_20261201"
s = json.loads((OUT / "summary.json").read_text())
validation = json.loads((OUT / "graph_validation.json").read_text())
assert s["complete"] and validation["complete"] and s["all_output_ids_equal"]
arms = ("head_value_only", "head_private_window", "head_team")
labels = dict(zip(arms, ("A1：value-only W1", "A8：私有准备 W8", "T8：共享准备 W8")))
metrics = (
    ("prefill-kernel", "prefill_kernel_ms"),
    ("prefill-KDA-layer", "prefill_layer_ms"),
    ("e2e-prefill", "e2e_prefill_ms"),
    ("decode-kernel", "decode_kernel_ms"),
    ("decode-KDA-layer", "decode_layer_ms"),
    ("e2e-decode", "e2e_decode_ms"),
    ("e2e-total", "e2e_total_ms"),
)
pairs = (
    "head_value_only_to_head_private_window",
    "head_value_only_to_head_team",
    "head_private_window_to_head_team",
)
kernel_ratios = [s["serving_ratios"][p]["prefill_kernel_ms"]["gm"] for p in pairs]
lines = [
    "# AMX KDA 单 head 多核并行原因诊断",
    "",
    "诊断完成。value-only 的主要限制是重复 preparation 与 value 路径没有线性减半；"
    "共享 preparation 的主要限制是准备/消费的服务成本和窗口依赖抵消了减少的计算量。"
    "连续 core 紧循环的热执行状态扩大了共享方案的收益，真实 serving 的增量较小。"
    "本轮增加了同样采用 W8 的私有准备对照，能够进一步区分窗口批处理与整个共享准备方案。"
    "没有发现本轮测试覆盖内的输出、state 更新或派发错误。",
    "",
    "以下先按项目约定给出七指标。模型 Kimi-Linear-48B-A3B-Instruct，"
    "revision `e1df551a447157d4658b573f9a695d57658590e9`，选定 decoder layer1，"
    "B1/H32/D128、64 个物理核、8192 输入 token、32 输出 token。"
    "实际执行为两次 4096-token EXTEND 和 31 次 DECODE。",
    "",
    "A1 = value-only，两个核各重复准备，逐 chunk 立即消费（W1）；"
    "A8 = 两个核各重复准备 W8，再消费私有窗口；"
    "T8 = 两个核分摊 W8 准备，经局部 barrier 后消费共享窗口。"
    "三路均将 value/state 按 64 行分给每个核。",
    "",
    "| 指标 | A1 ms | A8 ms | T8 ms | A1→A8 | A1→T8 | A8→T8 | 最大 A/A |",
    "|---|---:|---:|---:|---:|---:|---:|---:|",
]
for label, key in metrics:
    vals = [s["serving"][a][key]["median_ms"] for a in arms]
    ratios = [s["serving_ratios"][p][key]["gm"] for p in pairs]
    aa = max(s["serving"][a][key]["aa_max_pct"] for a in arms)
    lines.append("| "+label+" | "+" | ".join(f"{v:.3f}" for v in vals)+" | "+
                 " | ".join(f"{r:.3f}×" for r in ratios)+f" | {aa:.1f}% |")
lines += [
    "",
    "每个实现做两次独立模型加载，每次 3 个预热请求、6 个正式请求，即每实现 12 个主请求。"
    "顺序为 A1-0/A8-0/T8-0/T8-1/A8-1/A1-1；每个服务进程始终只执行一个实现。"
    "毫秒为两个进程各自请求中位数的中位数；比值为按 seed 配对的进程中位数比值的几何平均。"
    "A/A 为同进程请求 0/1、2/3、4/5 的相对差的最大值。"
    "这是一轮固定实现的方法学诊断，未采用同一模型加载内两个 baseline 包围候选的正式设计；"
    "超过 5% A/A 的项目也没有通过正式门槛。表中 layer、E2E、decode 差异不能全部归因到 prefill core。"
    "不同列独立汇总的中位数不必相加或相除得到另一个展示值。",
    "",
    f"本轮 A1→A8 的 kernel 配对 GM 为 {kernel_ratios[0]:.3f}×，"
    f"A1→T8 为 {kernel_ratios[1]:.3f}×，A8→T8 为 {kernel_ratios[2]:.3f}×。"
    "私有 W8 提供了一个更有效的对照：此前 A1→T8 同时改变了批处理窗口和准备数据的共享方式，"
    "不能把全部增量叫作消除重复 preparation 的收益。"
    "既有同图三路径 8K serving 复核为 O→A1 1.204×、A1→T8 0.999×、O→T8 1.203×，"
    "该轮 kernel 最大 A/A 为 15.1%；它与本轮是两个不同实验，未混合汇总。",
    "",
    "**Value-only 的工作量与缩放限制。**",
    "",
    "检查 `cooperative_head.inc` 的 replicated 分支（服务器源码 244–254 行）："
    "每个 rank 都遍历该 head 的全部 chunk，调用同一个 `prepare`，随后只消费自己的 64 个 value 行。"
    "Q/K 归一化、gate exp、incoming operand、块内 F/L 系数和 weighted K 都被重复计算。"
    "state 和输出按 value 行切分，时间 chunk 仍顺序推进，因此新增核数不能让全部工作减半。",
    "",
]
p = s["replay_profiles"]["warm"]
o = p["O1"]["critical"]
a = p["A1"]["critical"]
ideal = (o["prep_ms"]+o["consume_ms"])/(o["prep_ms"]+o["consume_ms"]/2)
consume_scale = o["consume_ms"]/a["consume_ms"]
lines += [
    "| 同代码、独立 core 热调用，关键 worker 中位 | O1 单核/head | A1 双核/head |",
    "|---|---:|---:|",
    f"| preparation | {o['prep_ms']:.3f} ms | {a['prep_ms']:.3f} ms |",
    f"| value 消费 | {o['consume_ms']:.3f} ms | {a['consume_ms']:.3f} ms |",
    f"| worker loop | {o['loop_ms']:.3f} ms | {a['loop_ms']:.3f} ms |",
    "",
    f"准备约占原关键路径的 {100*o['prep_ms']/(o['prep_ms']+o['consume_ms']):.1f}%；"
    f"即使消费理想减半，上限也只有 {ideal:.3f}×。"
    f"实际消费只缩短 {consume_scale:.3f}×，准备还略慢，所以整体约 1.2× 是符合阶段成本的结果。"
    "这些是独立 observer 的阶段中位数，不能当作正式 serving 时钟，逐列中位也不要求严格相加。",
    "",
    "每个 chunk 的三次 GEMM 从 `(64,128,128)/(32,128,32)/(128,128,32)` "
    "拆成每个 worker 的 `(64,64,128)/(32,64,32)/(64,128,32)`（M,N,K）。"
    "每个 head 的 GEMM 调用数因此翻倍；value FLOPs 减半，调用、打包和三角求解成本没有同样减半。"
    "RV64 仍是 16 的整数倍，不能简单说成 AMX tile 未填满。"
    "既有 13 阶段拆分测得 incoming/outgoing GEMM 的单 worker 缩短分别约 1.51×/1.46×，"
    "支持小面板消费缩放不足；尚未把固定调用成本和频率影响各自定量分开。",
    "",
    "**共享 preparation 减少次数，但增加生产/消费成本与窗口依赖。**",
    "",
    "T8 的共享分支（服务器源码 256–278 行）每核准备窗口内 4 个 chunk，经过 team-local barrier 后"
    "消费全部 8 个 chunk 的半个 value/state。每次 4K 每 worker 的 prepare 调用数由 128 降为 64，"
    "consume 调用数仍为 128。本轮真实 serving 的 worker trace 逐次核对了这些次数。"
    "所以没有发现共享方案误走 replicated 或仍做两遍 preparation 的派发问题。",
    "",
    "新增 A8 每核也先准备 W8 再消费 W8，但使用私有缓冲并重复准备全部 chunk，"
    "没有跨核窗口 barrier。A8 与 T8 使用同样的消费微内核和 state/value 切分。"
    "A8 每 worker 分配一次 W8 私有缓冲，T8 复用调用线程持有的共享双缓冲；"
    "缓冲布局及分配策略仍有差异，因此此对照比较整个私有/共享方案，不能单独归因某个缓存事件。",
    "",
    "| 64 worker 累计 CPU 时间，单次 4K | A1 | A8 | T8 |",
    "|---|---:|---:|---:|",
]
for label, field in (
    ("热调用 preparation", "prep_cpu_sum_ms"),
    ("热调用 consume", "consume_cpu_sum_ms"),
    ("热调用 wait", "wait_cpu_sum_ms"),
    ("20 ms 间隔 preparation", "prep_cpu_sum_ms"),
    ("20 ms 间隔 consume", "consume_cpu_sum_ms"),
    ("20 ms 间隔 wait", "wait_cpu_sum_ms"),
):
    condition = "idle20" if label.startswith("20") else "warm"
    vals = [s["replay_profiles"][condition][arm][field] for arm in ("A1", "A8", "T8")]
    lines.append("| "+label+" | "+" | ".join(f"{v:.3f} ms" for v in vals)+" |")
cold = s["replay_profiles"]["idle20"]
prep_saved = cold["A8"]["prep_cpu_sum_ms"]-cold["T8"]["prep_cpu_sum_ms"]
consume_extra = cold["T8"]["consume_cpu_sum_ms"]-cold["A8"]["consume_cpu_sum_ms"]
lines += [
    "",
    "这张表是所有 worker 的 CPU 时间之和，不是 operator wall time。"
    "三个独立进程，每条件/实现共 12 次 observer 调用；CPU 时钟与普通延迟测试分开。"
    f"20 ms 间隔时，T8 相对 A8 省约 {prep_saved:.1f} ms 准备 CPU 时间，"
    f"消费 CPU 时间却多约 {consume_extra:.1f} ms，再加约 {cold['T8']['wait_cpu_sum_ms']:.1f} ms 自旋等待。"
    "减少的计算量与新增服务成本处于同一量级，不能期待准备次数减半直接变成 wall time 的准备耗时减半。"
    "这是跨调用阶段中位的数量级比较，不能把三个独立中位数严格相加作为因果分解。",
    "",
    "W8 私有准备在三进程热 replay 中相对 A1 的配对 GM 为 "
    f"{s['replay']['warm']['A8']['paired_speedup_gm']:.3f}×，进程范围 "
    f"{min(s['replay']['warm']['A8']['paired_process_ratios']):.3f}–"
    f"{max(s['replay']['warm']['A8']['paired_process_ratios']):.3f}×；"
    "它增加活跃准备缓冲却提高性能，说明“窗口变大必然让缓存更差”不能作为本问题的解释。"
    "该 replay 的 A/A 也超过 5%，此数字是探索性证据。",
    "",
    "**真实 serving 的线程阶段。**",
    "",
    "另用诊断 graph 为 A1/A8/T8 各做一次独立模型加载，1 次预热、2 次主请求，"
    "每实现有 4 次 layer1 4K worker profile。每个 chunk 的 CPU 和 wall 时钟都会扰动短阶段，"
    "尤其 A1/A8 的准备计时次数比 T8 多；下面只用于定位，未混入前面的七指标主表。",
    "",
    "| 真实 layer1，单次 4K，中位 | A1 | A8 | T8 |",
    "|---|---:|---:|---:|",
]
for label, key in (
    ("critical worker preparation", "critical_prep_ms"),
    ("critical worker consume", "critical_consume_ms"),
    ("critical worker wait", "critical_wait_ms"),
    ("critical worker loop", "critical_loop_ms"),
    ("critical worker CPU", "critical_cpu_ms"),
    ("partner preparation", "partner_prep_ms"),
    ("partner consume", "partner_consume_ms"),
    ("64 worker preparation CPU sum", "prep_cpu_sum_ms"),
    ("64 worker consume CPU sum", "consume_cpu_sum_ms"),
    ("64 worker wait CPU sum", "wait_cpu_sum_ms"),
    ("worker wall−CPU 最大差", "worker_wall_minus_cpu_max_ms"),
):
    vals = [s["serving_profiles"][arm]["medians"][key] for arm in arms]
    lines.append("| "+label+" | "+" | ".join(f"{v:.3f} ms" for v in vals)+" |")
real_private = s["serving_profiles"]["head_private_window"]["medians"]
real_shared = s["serving_profiles"]["head_team"]["medians"]
lines += [
    "",
    f"真实 serving 中，相对 A8，T8 的 prepare 调用次数减半，准备 CPU 时间却只减少 "
    f"{100*(1-real_shared['prep_cpu_sum_ms']/real_private['prep_cpu_sum_ms']):.1f}%"
    f"（约 {real_private['prep_cpu_sum_ms']-real_shared['prep_cpu_sum_ms']:.1f} ms）；"
    f"消费 CPU 时间增加 {100*(real_shared['consume_cpu_sum_ms']/real_private['consume_cpu_sum_ms']-1):.1f}%"
    f"（约 {real_shared['consume_cpu_sum_ms']-real_private['consume_cpu_sum_ms']:.1f} ms），"
    f"另有 {real_shared['wait_cpu_sum_ms']:.1f} ms 等待。"
    "这是 64 worker 累计、独立阶段中位的数量级比较，说明准备计算节省为何没有留下净性能收益；"
    "不将这些中位数严格相加作为 wall time 的因果分解。",
    "",
    "CPU 时间只累计线程得到 CPU 的时间，wall 还包含线程被调度出去的时间。"
    "这组记录区分计算/自旋服务时间和调度间断，但仍不能用 CPU 时间进一步区分频率、cache miss 与指令数量。"
    "表中的 critical worker 沿用现有 profile 约定，指每次调用 loop 最长的 worker，"
    "partner 为其同 team 搭档。各 worker 在 scratch 分配之后分别开始计时，起点并不完全一致；"
    "最长 loop 不是严格统一时间基准下最晚完成的线程，不能用它精确重建整个 critical path。"
    "不同调用可由不同 rank 成为最长 loop，独立中位数不能相减当作某个 barrier 的成本。",
    "",
    "双缓冲保证复用安全，没有专门生产者与消费者构成的独立流水线："
    "同一核依次执行准备、窗口 barrier、消费，下一轮再准备。"
    "两核的消费与下一轮准备可以局部交叠，但每次 barrier 都让推进速度受搭档完成时间约束。"
    "因此减少总 CPU 工作量，并不保证关键路径按相同比例减少。",
    "",
    "**已有控制排除的简单解释。**",
    "",
    "- 现有实现整次 prefill 只进入一个 OpenMP parallel 区，窗口使用局部 team barrier，"
    "没有每窗口 fork/join，也没有这条 T8 路径的全局 barrier。",
    "- 同款空 barrier 17 次仅约 2.35–3.13 µs；真实计算中约 0.7 ms 的 critical wait 主要是"
    "等待搭档工作结束，不能将它当作同等大小的可删除原子指令开销。"
    "既有 W8→W16 serving 对照把窗口 barrier 数近乎减半，配对 GM 0.979×，未得到稳定改善。",
    "- 同输入、交错 Q/K/V stride、相同二进制、SGLang 绑定方式、1 GiB LLC 驱逐和固定实现"
    "独立服务进程等既有控制，均未单独解释热 core 与 serving 的差异。"
    "20 ms 间隔会让 worker 计算服务时间本身增加，不能只叫一次线程唤醒开销。",
    "- 同物理域配对的既有负面对照未发现跨域严重退化。该主机是单 socket、单逻辑 NUMA 节点，"
    "不能将源码的 CPU/40 人为域分组直接称为跨 socket/UPI。",
    "- 既有后台审计未发现足够大的持续外部占用解释 A1/T8 持平。主机无 CPU isolation，"
    "本轮仍保留 A/A 与原始单请求尖峰，不将这些控制视作排除所有瞬时干扰的证明。",
    "",
    "缓存与频率仍是底层机制的候选。每个 Prepared 实测 31,232 bytes（30.5 KiB），"
    "W8 活跃窗口 244 KiB、双缓冲 488 KiB/head，32 个 team 总缓冲 15.25 MiB。"
    "共享数据的写入、读取和复用跨核，而私有窗口在生产核消费；"
    "本轮直接测到了整个共享方案的生产/消费服务成本增加，"
    "尚未量化其中 cache ownership、L1/L2 miss 或频率各占多少。"
    "容器的 perf_event_open 返回 EPERM，未修改容器安全配置或 CPU/kernel 设置获取 PMU，"
    "所以报告没有把“降频”或某一级 cache miss 写成已证实的唯一原因。",
    "",
    "**对优化方向的影响。**",
    "",
    "1. value-only 用于 head 任务不足的长 prefill；当有效 request×head 已占满 core budget 时，"
    "拆 value 会增加任务波次和重复准备。既有 B2/H32/P64 几何控制只有约 0.754×，"
    "不应全局启用。decode 与短 prefill 仍应依各自成本选择。",
    "2. 优先继续验证私有 W4/W8 分阶段执行，以及 RV64 的 pack/GEMM/solve 成本。"
    "本轮 A8 是可复查的隔离诊断原型，尚未改默认路由。",
    "3. 共享 preparation 需要降低共享操作数消费服务成本，并减少两核阶段不均带来的等待；"
    "只替换自旋原语或扩大窗口没有现有实测支持。"
    "真正生产/消费流水线、缓冲布局或分工改变须分别做匹配对照。",
    "4. core 已约占完整 KDA layer 的 12%。如果同一层的其余成本不变，"
    "core 再快 1.2× 只对应 layer 约 1.020×；即使 core 快 2×，layer 也只有约 1.064×。"
    "该计算只解释同层边界，不将单层 core 份额外推成 E2E 归因；decode、其他层和调度还会进一步影响 total。",
    "",
    "**验证、版本与材料。**",
    "",
    f"- 新增 core replay {s['validation_count']} 次逐位比对，完整 graph {validation['comparisons']} 次，"
    f"共 {s['validation_count']+validation['comparisons']} 次输出/state 比对全部通过。"
    "graph 验证还检查卷积 state，覆盖短 prefill、chunk/window 尾部、safe gate、8K 和 decode。",
    "- 36 个未加 worker 计时的主请求和 6 个 observer 主请求共 42 个请求，"
    "全部 32 个生成 token IDs 完全相同。各自 warmup 不计入这些主请求数。",
    "- 全部代码执行、构建、验证、replay、serving 和结果分析在 Docker `amx-a3b-bench` 内完成。"
    "Host 只用于 SSH、文件传输、环境查看、flock 与 Docker orchestration。",
    "- 镜像 ID `sha256:803a155b27835721da96406a79bd12be027adb72eefacf7e2262a21239504503`；"
    "主机 Xeon 6982P-C，物理核绑定 `8-29,48-68,88-108`，无 CPU quota。",
    "- cooperative 源 SHA256 `"+s["build_receipt"]["candidate_sha256"]+"`；"
    "diagnostic core SHA256 `"+s["build_receipt"]["binary_sha256"]+"`。"
    "graph SHA、模型 revision、源文件 SHA、输入 stride 和 launch 命令见各进程 status 与构建收据。",
    "",
    "服务器源码：`/home/zhouyukun.zyk/agent-benchmark/projects/amx-auto-research/"
    "research/kda_system/intra_head_diagnosis_20261201/`；"
    "原始结果：同项目下 `reports/kda_system/intra_head_diagnosis_20261201/`。"
    "本报告、脚本与结果副本同步到 Mac 当前工作目录的"
    " `research/kda_system/intra_head_diagnosis_20261201/`，结果在其中的 `evidence/`。",
    "",
    "原始 [summary.json](summary.json)、[replay_seed0.json](replay_seed0.json)、"
    "[replay_seed1.json](replay_seed1.json)、[replay_seed2.json](replay_seed2.json)、"
    "[serving](serving/)、[graph_validation.json](graph_validation.json) 保留逐窗口、逐请求和逐 worker 时钟。"
    "构建/运行入口为源码目录中的 `build_diagnostic.py`、`build_serving_controls.py`、"
    "`run_replay_host.sh`、`run_serving_host.sh`、`validate_graph.py`、`analyze.py`。",
    "",
]
(OUT / "DIAGNOSIS_CN.md").write_text("\n".join(lines), encoding="utf-8")
print("DIAGNOSIS_REPORT_COMPLETE", OUT / "DIAGNOSIS_CN.md", flush=True)
