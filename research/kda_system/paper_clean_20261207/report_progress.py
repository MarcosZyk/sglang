"""Generate a transparent progress report from the actual acceptance records."""
from pathlib import Path
import json
assert Path("/.dockerenv").exists()
HERE=Path(__file__).resolve().parent;OUT=HERE/"evidence"
p=json.loads((OUT/"progress_acceptance.json").read_text())
detail=json.loads((OUT/"detail_routing_storage_validation.json").read_text())
inv=json.loads((OUT/"raw/exp1_inventory/inventory.json").read_text())
flops=json.loads((OUT/"raw/exp1_inventory/flops.json").read_text())
decode=json.loads((OUT/"numeric_decode_all_batches.json").read_text())
drows=[r for r in decode["records"] if r.get("steps")==64]
assert len(drows)==5 and all(all(e["bitwise"] for e in r["errors"]) for r in drows)
short=[r for r in decode["records"] if r.get("scope","").startswith("diagnostic")]
short_nrms=max(r["errors"][0]["nrms"]*100 for r in short)
requests=sum(r["completed_main_requests"] for r in p["runs"])
windows=sum(r["audited_forward_windows"] for r in p["runs"])
n=p["numerical_prefill"]
lines=[
"# Review 修复与当前验收状态",
"",
"**publication_pass=false：当前交付是修复、功能验收与失败轮次的完整诊断证据。正式 EXP-1～EXP-5 时延/收益尚未通过验收。**",
"",
"基于 review ffa112cee5，在独立分支 research/amx-kda-paper-clean-20261207 工作，保留旧实现与旧数据。全部编译、运行、数值核验、统计和归档在 amx-a3b-bench Docker 内执行。",
"",
"## 已修复的实施问题",
"",
"- libgomp 的 native binder 会排序 CPU bitmask，现按 worker ID 重新绑定；前 32 个 head worker 始终为 11/11/10 分布。",
"- libnuma 在 Torch 缩窄 launcher affinity 前初始化，启动子解释器恢复计算核集合，修复单核 allowed mask 导致的 native bind 崩溃。",
"- preparation/consume 图的 FP32 prefix、临时平方、均值、beta、bias/factor 使用持久 workspace，并在模型初始化时预留本轮最大形状；修复混合形状预热后的 pool miss。",
"- 修复 thread_local chunk 元数据的 worker 引用、G 的 tiny-prefill 返回契约和关闭 profiling 时的阶段时钟。",
"- decode 和 prefill 两端使用同样的公共 FP32 conv、MoE arena、activation pool；工程修复不计入算法收益。",
"- 客户端使用 CPU119，HTTP/tokenizer/detokenizer 及已识别辅助线程使用 116–118，OpenMP 计算 worker 保留自己的核预算。",
"- 安全清理当前 UID 下、未被任何可审计进程引用的历史 IPC buffer；无法审计时保留 buffer 并记录 deferred。",
"- 冻结真实互异的 16 条 128-token 请求、校验 SSE 输出、实际 EXTEND/DECODE 几何、cache=0；直接 A/C/A 统计禁止跨边相乘。",
"",
"## 功能与正确性验收",
"",
f"- B=1、T=1K/2K/4K/8K/16K/32K：G/S1/S2/S3/S64 与冻结实现逐位一致，S1/S2/S3/Shared/Uniform1 同算法输出及状态逐位一致。G 与 AMX 最大输出 NRMS 为 {n['max_output_nrms_pct']:.6f}%，最大 state NRMS 为 {n['max_state_nrms_pct']:.6f}%，全部小于 2%。",
"- 16K 输入在 P=32/48/80 下也通过同算法逐位与跨算法 NRMS 验收；64 核由上述六长度核验覆盖。",
"- decode B=1/2/4/8/16：真实服务中的每臂 2 次验证请求，共 20 次完整 64-token 请求，Base/FuseRow1 输出 token 逐位一致。对真实 decode capture 连续 replay 64 步，输出、conv state、KDA state 全部逐位一致。",
"- B=1 FuseAlg2/Team64 数值逐位一致。L1 tile 的 state 全部逐位一致；Alg1 的 FP32 readout 仅有约 1.50e-7 相对 NRMS，其他 L1 变体 readout 逐位一致。",
"- 8K V7 粗/细 profiling 开关与无插桩输出、状态逐位一致，重构的 conv→gate/prefix→core→norm 与完整 G graph 逐位一致。分层插桩也通过真实 serving 功能验证；插桩开销 <3% 仍需正式配对验收。",
f"- 两版噪声诊断中，{requests} 个完整 main 请求、{windows} 个同步 forward 窗口的显式持久 workspace 扩容与 pool miss 均为 0。该审计覆盖已列出的持久 buffer/arena；不等同于全部库内部小型临时分配计数为零。",
"",
"## 互异 prompt 的 MoE 路由证据",
"",
"以下是独立诊断加载中 Layer1 每步的 routed expert union，来自 2 次相同请求、每次 63 个 DECODE frame；不含始终执行的 shared expert。这里不引用验证请求的时延。",
"",
"| B | 平均专家 union/步 | min–max | 所有请求路由相同的 frame |",
"|---:|---:|---:|---:|"]
for r in detail["routing"]:
 lines.append(f"| {r['batch']} | {r['routed_expert_union_mean']:.3f} | {r['routed_expert_union_min']}–{r['routed_expert_union_max']} | {r['all_requests_same_route_frames']}/126 |")
lines += [
"",
"多请求 batch 的所有 126 个 frame 均没有重复请求式的路由塌缩。输入选择不依据时延，provenance 和 SHA256 已冻结。",
"",
"## 已完成的 EXP-1 静态核算",
"",
f"8K 单请求、Layer1 的逻辑 dot/GEMM/inverse FLOPs 中，recurrent core 占 {flops['core_fraction_pct']:.6f}%。FMA=2，排除 cast、exp/softplus、norm、packing、top-k 等非矩阵工作；这项核算不推导 latency bound。",
"",
"V7 的跨阶段逻辑暂存字节如下。prefix 借自 graph workspace；不计线程 GEMM packing scratch、输入/输出和超出当前 T 的 retained capacity。",
"",
"| T | V7 owned core MiB | borrowed prefix MiB | 合计 MiB |",
"|---:|---:|---:|---:|"]
for T in (1024,2048,4096,8192,16384,32768):
 core=next(r["MiB"] for r in inv["rows"] if r["T"]==T and r["tensor"]=="TOTAL")
 prefix=next(r["MiB"] for r in inv["rows"] if r["T"]==T and r["tensor"]=="prefix")
 lines.append(f"| {T} | {core:g} | {prefix:g} | {core+prefix:g} |")
raw=detail["raw_activations"]
lines += [
"",
"8K snapshots 精确为 128 MiB，diag 另占 16 MiB；8K V_mat 合计 720 MiB，约 755 MB。旧的近似字节数需要替换，并保持 MiB/MB 口径明确。",
"",
f"真实 8K serving 的四个 raw input view 合计 {raw['logical_bytes']/(1<<20):g} MiB，涉及两块 parent storage，共 {raw['unique_storage_bytes']/(1<<20):g} MiB。按已观测 token 维度线性核算，32K 为逻辑 {raw['scaled_32k_logical_bytes']/(1<<20):g} MiB、storage {raw['scaled_32k_storage_bytes']/(1<<20):g} MiB，后者约 1.361 GB。32K storage 数值是从 8K shape/stride 与源码构造推导，尚非独立现场观测。",
"",
"Core 粗阶段保留 inter coeff + full inverse 的合计命名；细阶段分别输出 inter coeff / full inverse、operand / U / Z / Kend，以及 snapshot、重排、Q×gate、readout。尚未用失败环境中的时延更新论文章节。",
"",
"## Stage0 拒绝原因",
"",
"本轮固定 ACTIVE、ordered balanced binding、每加载 5 组 A/C/A；v5 每臂 3 样本，v6 修复服务进程抢核后每臂 5 样本。保留所有完整请求及未组成完整 pair 的样本，没有删慢样本。以下只是诊断 A/A，不是正式收益表。",
"",
"| run | case | metric | pairs | median A/A % | max A/A % |",
"|---|---|---|---:|---:|---:|"]
for run in p["runs"]:
 for r in run["aa"]:
  if r["metric"] in ("prefill_kernel_ms","decode_operator_ms","layer1_ms"):
   lines.append(f"| {run['run']} | {r['case']} | {r['metric']} | {r['total_pairs']} | {r['median_aa_pct']:.3f} | {r['max_aa_pct']:.3f} |")
lines += [
"",
"v5 在一个完整加载后拒绝，v6 在已确认超标后停止。两版均没有完成三加载 Stage0 验收。未启动正式矩阵，也没有把单元格偶然满足门槛视为整轮通过。",
"",
"宿主机实际 0–239 全部在线、SMT active=1；容器展示的 96 核 online 列表经过过滤。分配的 96 个物理核对应 96 个仍在线、位于容器之外的 SMT 兄弟，例如 CPU8/128、48/168、88/208。实际宿主进程的亲和范围覆盖这些线程。CFS quota 无限制、nr_throttled=0。物理核独占未成立；这项环境事实不把每次偏差都归因于同一干扰。",
"",
"需要管理员安排同时覆盖测试物理核与其 SMT 兄弟的独占时段，或提供专用机器。尚未修改共享宿主机的全局 CPU/SMT 配置。隔离范围和恢复原则见 ../HOST_ISOLATION_CN.md。",
"",
"## 输入来源、边界与剩余工作",
"",
"- Prefill 保留旧 6843-token 序列的 controlled text replay，复现 ServeGen 请求几何；natural check 已准备非循环 Gutenberg 长文输入。",
"- 公开 ServeGen 未提供旧请求原文；decode 改用 ShareGPT 首批满足长度条件的 16 条互异真实请求。不能称其为原 ServeGen 文本，URL、选择规则、文件 SHA256 均在 inputs/provenance.json。",
f"- 短/packed decode-prefill 的 G 与 AMX 跨算法对照属于诊断，最大输出 NRMS 为 {short_nrms:.4f}%；该边界没有被标为 NRMS<2% 通过。正文 G→Final 验收范围为单请求 T≥1K；decode 两端使用相同 S3 prefill。",
"- 新三加载 Stage0 通过后：先直接配对裁决 S3/Shared，再锁定 Final；完成 64 核六长度直接对照与全部 ablation、自然文本抽查、decode 主/冷缓存实验、32/48/64/80 核扩展，并完成 EXP-1 插桩开销验收。",
"- 仅正文 EXP-1～5，没有追加附录实验。当前不提供正式 GM、latency 图或模型 Amdahl 收益结论。",
"",
"原始 JSONL 已无损 gzip，所有记录和 SHA256 清单在 file_manifest.json；activation .pt capture 留在 AMX 服务器，数值证据保留其 SHA256。实际依赖源码与原 build.ninja/receipt 在 ../frozen_native/，现有源码与二进制未被覆盖。",
""]
(OUT/"REPORT_CN.md").write_text("\n".join(lines))
print("PROGRESS_REPORT_WRITTEN",OUT/"REPORT_CN.md",flush=True)
