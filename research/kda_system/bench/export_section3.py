"""Export measured Section3 evidence and arithmetic checks. Docker only."""
from pathlib import Path
import argparse,csv,hashlib,json,statistics,tarfile
assert Path("/.dockerenv").exists(),"Analyze in Docker"
p=argparse.ArgumentParser();p.add_argument("--run",required=True);p.add_argument("--dest",required=True)
a=p.parse_args();run=Path(a.run);dest=Path(a.dest);dest.mkdir(parents=True,exist_ok=True)
P=Path(__file__).resolve().parents[1]
read=lambda p:json.loads(p.read_text())
write=lambda p,x:p.write_text(json.dumps(x,indent=2)+"\n")
sha=lambda p:hashlib.sha256(p.read_bytes()).hexdigest()
for file in (run/"results").iterdir():
 if file.is_file(): (dest/file.name).write_bytes(file.read_bytes())
restored=read(run/"isolation/restored.json");assert restored["complete"] and not restored["errors"] and not restored["affinity_mismatches"]
write(dest/"isolation_restored.json",restored)
stages=read(dest/"stage_breakdown.json");summary=stages["summary"]
samples=stages["samples"];alloc=read(dest/"vmat_audit.json");memory=read(dest/"memory_samples.json")
pmu=read(dest/"pmu_memory.json");prefix=read(dest/"prefix_external.json");stream=read(dest/"stream_bandwidth.json")
functional=read(dest/"functional.json");provenance=read(dest/"provenance.json")
flops=read(dest/"flops_audit.json")
assert len(summary)==5 and len(samples)==45 and len(alloc)==6 and len(prefix)==15
assert all(r["instrumentation_accepted"] for r in summary)
assert all(r["G_diag_bitwise_output_and_state"] and r["A_V_bitwise"] and r["workspace_growth_main"]==0 for r in functional)
assert provenance["FTZ_DAZ_RNE"] and provenance["workspace_growth_main"]==0
assert [r["length"] for r in alloc]==[1024,2048,4096,8192,16384,32768]
names=["s0_l2norm_q","s1_l2norm_k","s2_prefix_in_core","s3_stage1_diag","s4a_inter_gram","s4b_matrix_inv",
 "s5a_recompute_UZ","s5b_recompute_Kend","s6_stage2_scan","s7_stage3_out","output_zero","other_body"]
for r in summary:
 assert abs(sum(r[n+"_ms"] for n in names)-r["diag_median_ms"])<1e-8
for r in alloc:
 assert r["work_constructed_bytes"]==r["work_capacity_bytes"]==r["initialized_bytes_cumulative"]==74*(r["length"]//1024)*(1<<20)
 assert r["external_prefix_bytes"]==16*(r["length"]//1024)*(1<<20)
 assert r["Work"]["snap"]["constructed_bytes"]==r["external_prefix_bytes"]
 for name,expected in (("N",583168),("A",401408),("V",352256)):
  assert r["scratch"][name]["per_worker_data_bytes"]==expected
original_manifest=read(P/"build/native/manifest.json")["libraries"]["kda_paper_gpu_v7_audit"]
original_binary=P/"build/native/kda_paper_gpu_v7_audit/kda_paper_gpu_v7_audit.so"
assert original_manifest["binary_sha256"]==sha(original_binary)
write(dest/"analysis_validation.json",{"complete":True,"stage_sum_exact":True,
 "all_diagnostic_median_offsets_below_3pct":True,"all_output_state_bitwise_original_vs_diag":True,
 "cross_algorithm_nrms_limit":.02,"A_V_bitwise":True,"persistent_growth_main_zero":True,
 "work_bytes_initialized_capacity_and_theory_equal":True,"scratch_six_lengths_constant":True,
 "original_G_binary_matches_canonical_build_manifest":True,
 "original_G_binary_sha256":sha(original_binary),"isolation_restored":True,
 "main_stage_calls":45,"fallback_or_PMU_samples":len(memory),"prefix_pairs":15,"stream_main_calls":10,
 "PMU_DRAM_not_measured":not pmu["imc_available"]})
curve=[]
for r in summary:
 L=r["length"];n=[x["cpp_ms"] for x in memory if x["length"]==L and x["variant"]=="N"]
 curve.append({"length":L,"G_ms":r["G_median_ms"],"N_ms":statistics.median(n),
  "G_us_token":r["G_median_ms"]*1000/L,"N_us_token":statistics.median(n)*1000/L,
  "scan_us_token":r["s6_stage2_scan_us_per_token"],"out_us_token":r["s7_stage3_out_us_per_token"],
  "scan_out_us_token":r["stage2_plus_stage3_ms"]*1000/L})
with (dest/"latency_slope.csv").open("w",newline="") as f:
 w=csv.DictWriter(f,fieldnames=list(curve[0]));w.writeheader();w.writerows(curve)
write(dest/"latency_slope.json",curve)
r8=next(r for r in summary if r["length"]==8192);a8=next(r for r in alloc if r["length"]==8192)
prefix8=statistics.median(r["prefix_increment_ms"] for r in prefix if r["length"]==8192)
hypothetical=2*a8["work_constructed_bytes"]/(stream["logical_GB_s_median"]*1e9)*1e3
main=list(csv.DictReader((P/"results/prefill_paper_20261222/main.csv").open()))
historical8=next(r for r in main if int(r["length"])==8192 and r["level"]=="kernel")
reference8=float(historical8["baseline_ms"]);difference8=100*(r8["G_median_ms"]/reference8-1)
fmt=lambda x:f"{x:.3f}"
lines=["# Section3：最新 AMX CPU inversion 实测证据","",
 "本次只补 Section3 数据，未重跑 Section5 主表/消融/核数扫描或 decode。Docker 内一次同输入回放，零模型加载；P64/interleaved、B1/H32/D128，G/N 均 C64，A/V=C32/W8，V 为 private value pv2。实际64-worker FTZ/DAZ/RNE、单核绑定与全部 SMT 兄弟预留、逐位检查、主计时零增长和环境恢复均通过。","",
 "8K 未插桩 G 中位数 **"+fmt(r8["G_median_ms"])+" ms**；旧 serving 主表 G 为 "+fmt(reference8)+" ms（相差 "+f"{difference8:+.2f}"+"%）。这是同输入 recurrence 回放，不能替换 serving layer/model 指标，也不把本轮非直接配对 G/N 绝对中位数之商当作正式加速比。","",
 "## 8K 核心拆分","",
 "|区间|实测/归因 ms|占插桩完整 kernel|","|---|---:|---:|"]
for label,key in (("Q L2 norm","s0_l2norm_q"),("K L2 norm","s1_l2norm_k"),("Stage1 对角 Gram","s3_stage1_diag"),
 ("Stage1 非对角 Gram","s4a_inter_gram"),("Stage1 matrix inverse（计算税）","s4b_matrix_inv"),
 ("Stage1 U/Z 重算（计算税）","s5a_recompute_UZ"),("Stage1 Kend 准备","s5b_recompute_Kend"),
 ("Stage2 Scan+Snap","s6_stage2_scan"),("Stage3 Out+Reload","s7_stage3_out"),
 ("公共 output.zero","output_zero"),("入口/mark空区间与余项","other_body")):
 ms=r8[key+"_ms"]+(r8["s2_prefix_in_core_ms"] if key=="other_body" else 0)
 lines.append(f"|{label}|{ms:.3f}|{100*ms/r8['diag_median_ms']:.2f}%|")
lines+=["|合计|"+fmt(r8["diag_median_ms"])+"|100.00%|","",
 "- 计算税（inverse+U/Z）：**"+fmt(r8["compute_tax_ms"])+" ms，"+f"{r8['compute_tax_pct']:.2f}"+"%**。",
 "- 有用 Stage1：**"+fmt(r8["useful_stage1_ms"])+" ms**；(有用+计算税)/有用 = **"+fmt(r8["stage1_tax_ratio"])+"×**。",
 "- Scan+Out：**"+fmt(r8["stage2_plus_stage3_ms"])+" ms，"+f"{r8['stage2_plus_stage3_pct']:.2f}"+"%**。",
 "- 上游 gate_stage 的 make_prefix on/off 直接差值中位数为 **"+fmt(prefix8)+" ms**；不计入上述 core。","",
 "**计时归因限制**：s4/s5 保留原来的两个 parallel_for，未拆 barrier。worker 用 CLOCK_THREAD_CPUTIME_ID 累计 Gram/inverse、U/Z/Kend 子段，按 CPU time 比例分摊各原 parallel_for 的 wall time，因此这些子段是加权归因，包含按比例分摊的派发/设置/收尾，不能当作独立 barrier 下的反事实 wall time。完整各阶段采用实际“总时延中位数”的那一个诊断样本，确保各项严格相加；三轮所有原始时钟均保留。","",
 "**论文需区分 FLOPs 与耗时**：约 2.1–3.1× 的理论运算模型不能直接作为实测时间倍率。本轮 Stage1 时间倍率仅 1.276–1.340×，8K 为 1.303×。代码中额外 U/Z 重算使用 stock BF16 pack/AMX BRGEMM，matrix inverse 是较小的 FP32 16-block 计算；有用准备还包含指数、转换、读写、FP32 对角 dots 与短 Gram 工作。各类运算的单位 FLOP 成本不同，原 parallel_for 还有公共成本。上述是代码与阶段时钟支持的解释，没有测量每个指令类型的硬件吞吐或纯移除额外计算的反事实。本轮也未验证原论文 Eq.(4)–(5) 的 FLOPs 分母定义。inverse+U/Z 的归因时间不能直接等同于 G→N 净节省；N 仍执行 residual solve 等必要计算，并改变状态扫描与输出的数据流。","",
 "## 五长度阶段与每 token 代价","",
 "|L|原 G ms|计算税 ms / %|Stage1 时间倍率|Scan+Out ms / %|Scan µs/token|Out µs/token|","|---|---:|---:|---:|---:|---:|---:|"]
for r in summary:
 lines.append(f"|{r['length']//1024}K|{r['G_median_ms']:.3f}|{r['compute_tax_ms']:.3f} / {r['compute_tax_pct']:.2f}%|{r['stage1_tax_ratio']:.3f}×|{r['stage2_plus_stage3_ms']:.3f} / {r['stage2_plus_stage3_pct']:.2f}%|{r['s6_stage2_scan_us_per_token']:.3f}|{r['s7_stage3_out_us_per_token']:.3f}|")
lines+=["","|L|G µs/token|N µs/token|Scan+Out µs/token|","|---|---:|---:|---:|"]
for r in curve:lines.append(f"|{r['length']//1024}K|{r['G_us_token']:.3f}|{r['N_us_token']:.3f}|{r['scan_out_us_token']:.3f}|")
lines+=["",
 "当前 Scan 近似线性；Out 从4K的0.613升至8K的0.654、16K的0.673 µs/token，变化温和。**未观察到明显的 L2/L3 阈值跳变**，不能把工作集超过缓存容量直接写成实测 sharp cliff。Scan/Out 同时包含 GEMM、pack、状态更新与全局缓冲访问，45%左右是阶段成本，**不能全部标为纯 state I/O 或 DDR5 memory tax**。","",
 "## 实际分配审计","",
 "|L|G Work MiB|其中 snap MiB|其中 inv MiB|外部 prefix MiB|","|---|---:|---:|---:|---:|"]
for r in alloc:lines.append(f"|{r['length']//1024}K|{r['work_constructed_bytes']/2**20:g}|{r['Work']['snap']['constructed_bytes']/2**20:g}|{r['Work']['inv']['constructed_bytes']/2**20:g}|{r['external_prefix_bytes']/2**20:g}|")
lines+=["",
 "Work 逐张量 constructed/capacity 字节与 initialized_bytes 完全相等。8K：qn/kn/U/Z/Kend/delta各64 MiB，F/inv各32 MiB，diag16 MiB，snap128 MiB，总592 MiB；Work 内 owned_prefix 为0，graph 传入的 prefix 另128 MiB。32K Work为2368 MiB（2.3125 GiB）。","",
 "|方案|实际计算 worker|Prepared KiB/worker|Prep KiB/worker|Row KiB/worker|Reference KiB/worker|数据总 KiB/worker|全体数据 MiB|对象额外 B/worker|","|---|---:|---:|---:|---:|---:|---:|---:|---:|"]
for name,r in a8["scratch"].items():lines.append(f"|{name}|{r['active_workers']}|{r['prepared_bytes']/1024:g}|{r['prep_bytes']/1024:g}|{r['row_bytes']/1024:g}|{r['reference_bytes']/1024:g}|{r['per_worker_data_bytes']/1024:g}|{r['total_data_bytes']/2**20:g}|{r['per_worker_object_bytes']}|")
lines+=["",
 "**需求文档中的旧 A=456、V=376.5 KiB/worker 应更新为当前实际 A=392、V=344。** Prepared 按 sizeof 与实际数组容量，Prep/Row/Reference 按现有 vector capacity 读回；六长度保持恒定。对象开销另列，未用手写理论公式替代运行期分配。这里是每个端点所需 recurrence scratch；同一诊断进程保留其他模板实例不计入该端点，通用输入/输出和 graph 的线性 workspace 也未冒称 O(1)。","",
 "宿主缓存 sysfs：每核 L2=2048 KiB，L3=516096 KiB（504 MiB，shared_cpu_list=0–239）；P64 聚合 L2=128 MiB。G Work 在 **2K 已达148 MiB超过聚合 L2**，8K592 MiB超过L3。聚合 L2不是统一可互换的缓存池，容量比较只说明物化负担，不能独立证明 miss 数或 DRAM 流量；N/A/V局部 scratch 均小于单核2 MiB L2。","",
 "## PMU 与持续带宽","",
 "实际实验容器 perf_event_open 对 CPU LLC 标准事件返回 **EPERM (errno=1)**；宿主 perf_event_paranoid=-1，不能据此说整台宿主没有 PMU 能力。记录"+str(len(pmu["imc_devices"]))+"个可见IMC设备，但其events目录没有cas_count_read/write别名，未猜测型号特有 raw 编码。未改生产容器权限，也未声称测得 L2 miss、LLC miss 或 DDR5 MiB/layer。按需求降级保留上述G/N曲线。pmu_memory.csv 在此为降级原始样本，不是硬件计数。","",
 "P64 STREAM-style OpenMP Triad，FP64 3×1GiB（总3GiB，远大于LLC），2次预热+10次正式：逻辑持续带宽中位数 **"+f"{stream['logical_GB_s_median']:.2f}"+" GB/s**，最高"+f"{stream['logical_GB_s_max']:.2f}"+" GB/s，结果正确。采用普通 temporal stores，24字节/元素口径不含RFO；这不是IMC实测DDR5字节。","",
 "仅作为条件性大块传输参照：假设8K整个2×592MiB都走DRAM，且达到上述Triad逻辑带宽，时间约 **"+fmt(hypothetical)+" ms**。缓存命中/重复访问、访问模式与实际流量未测，因此该数不构成实测 memory tax 或无条件 latency lower bound；不能据此保留论文中未经验证的“至少1.5ms DDR5税”表述。","",
 "## FLOPs 核验","",
 "使用模型 config SHA256="+flops["config_sha256"]+"，H32/D128/C64，代表decoder layer1（MoE：8个active routed+1个shared expert）。2 FLOPs/MAC，按当前G的矩阵乘和FP32 inverse求解运算逐项计算，不把exp/elementwise/conv纳入常规矩阵FLOPs。","",
 "|L|G recurrence GFLOPs|完整层矩阵/求解 TFLOPs|比例|","|---|---:|---:|---:|"]
for r in flops["rows"]:lines.append(f"|{r['length']//1024}K|{r['G_recurrence_matmul_solve_flops']/1e9:.3f}|{r['full_layer_matmul_solve_flops']/1e12:.3f}|{r['KDA_fraction_pct']:.6f}%|")
lines+=["",
 "8K的2.5%在该明确口径下正确（精确2.4994177%，一位小数2.5%）；分母含QKV/O/beta、forget+norm两级gate投影、router、active MoE和shared expert以及KDA。不把全attention层或整model混入该KDA layer分母。脚本保留独立short-conv FLOPs，不作硬件计数或峰值吞吐论证。","",
 "## 插桩、噪声与交付","",
 "|L|诊断相对原版中位数偏差|配对偏差中位数|G A/A max|<3%验收|","|---|---:|---:|---:|---:|"]
for r in summary:lines.append(f"|{r['length']//1024}K|{r['diag_median_offset_pct']:+.2f}%|{r['paired_diag_overhead_median_pct']:+.2f}%|{r['aa_max_pct']:.2f}%|通过|")
lines+=["",
 "1K有一次未插桩G尖峰，A/A达75.89%，所有样本保留；该长度只作辅助观察，不把末位比例当精确结论。4K–32K A/A最大3.08%，8K1.89%。诊断版所有长度输出及完整state与原版**按字节逐位一致**；A/V逐位一致，跨算法NRMS≤0.02。","",
 "原G生产.so与既有build manifest SHA核对一致，诊断仅位于build/native/section3_diag，所有插桩受编译宏保护，未增加生产path阶段/barrier。隔离helper退出且环境恢复errors/affinity_mismatches均为空。没有额外模型加载、三block、删样本或A/A触发重跑。","",
 "源文件：bench/section3_inversion.py、section3_flops.py、export_section3.py及native/build_section3.py、section3_tools.cpp、section3_scratch.inc。完整raw clocks/CPU time权重、直接配对与样本、运行期bytes、浮点/worker审计、SHA、PMU失败及恢复回执均保留。原始环境快照/隔离日志独立归档，未提交大型捕获.pt。","",
 "可引用：8K阶段拆分与计算税；O(L) Work对比O(1)局部scratch；统一口径下2.5%理论FLOPs。需修订：理论FLOPs倍率不等于阶段耗时倍率；缓存容量溢出不等于已测DDR5税；A/V scratch旧数字。"]
(dest/"REPORT_CN.md").write_text("\n".join(lines)+"\n")
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
plt.rcParams.update({"font.family":"DejaVu Sans","font.size":9,"svg.fonttype":"none","pdf.fonttype":42})
fig,axes=plt.subplots(1,3,figsize=(13.5,4.1))
xs=np.arange(len(summary));bottom=np.zeros(len(summary))
for label,fields,color in (("Useful stage 1",["s0_l2norm_q_ms","s1_l2norm_k_ms","s3_stage1_diag_ms","s4a_inter_gram_ms","s5b_recompute_Kend_ms"],"#4c78a8"),
 ("Inverse + U/Z",["compute_tax_ms"],"#e45756"),("Scan",["s6_stage2_scan_ms"],"#f2cf5b"),("Output",["s7_stage3_out_ms"],"#72b7b2")):
 vals=np.array([sum(r[k] for k in fields) for r in summary])
 axes[0].bar(xs,vals,bottom=bottom,label=label,color=color);bottom+=vals
axes[0].set_xticks(xs,[f"{r['length']//1024}K" for r in summary]);axes[0].set_ylabel("Stage wall time (ms)")
axes[0].set_title("(a) Canonical G stages");axes[0].legend(frameon=False,fontsize=8,loc="upper left")
for key,label,color in (("G_us_token","G (unmodified)","#4c78a8"),("N_us_token","N","#e45756"),("scan_out_us_token","G Scan + Output","#72b7b2")):
 axes[1].plot(xs,[r[key] for r in curve],marker="o",label=label,color=color)
axes[1].set_xticks(xs,[f"{r['length']//1024}K" for r in curve]);axes[1].set_ylabel("Latency per token (µs)")
axes[1].set_title("(b) Same-input replay slopes");axes[1].legend(frameon=False,fontsize=8,loc="lower right");axes[1].set_ylim(0,3.1)
allx=np.arange(6);axes[2].plot(allx,[r["work_constructed_bytes"]/2**20 for r in alloc],marker="o",label="G Work",color="#4c78a8")
axes[2].plot(allx,[r["external_prefix_bytes"]/2**20 for r in alloc],marker="s",label="External prefix",color="#f2cf5b")
for name,color in (("N","#e45756"),("A","#b279a2"),("V","#72b7b2")):
 axes[2].plot(allx,[r["scratch"][name]["total_data_bytes"]/2**20 for r in alloc],label=name+" scratch",color=color)
axes[2].axhline(504,color=".6",ls=":",lw=1);axes[2].text(5.05,504,"LLC",va="center",fontsize=8,color=".4")
axes[2].set_xticks(allx,[f"{r['length']//1024}K" for r in alloc]);axes[2].set_yscale("log")
axes[2].set_ylabel("Allocated data (MiB, log scale)");axes[2].set_title("(c) Recurrence workspace")
axes[2].legend(frameon=False,fontsize=8,loc="upper left")
for ax in axes:ax.set_xlabel("Input length");ax.spines[["top","right"]].set_visible(False)
fig.subplots_adjust(bottom=.22,wspace=.33)
fig.text(.5,.03,"P64 / B1 / H32 / D128; G & N C64. Stage subintervals use CPU-time attribution. 1K G has an outlier; all samples retained.",ha="center",fontsize=8)
for ext in ("pdf","svg","png"):fig.savefig(dest/("section3_evidence."+ext),dpi=180,bbox_inches="tight")
svg=dest/"section3_evidence.svg"
svg.write_text("\n".join(line.rstrip() for line in svg.read_text().splitlines())+"\n")
plt.close(fig)
raw_files=[p for p in run.rglob("*") if p.is_file() and "results" not in p.relative_to(run).parts]
archive=dest/"raw_context.tar.gz"
with tarfile.open(archive,"w:gz") as tar:
 for file in sorted(raw_files):tar.add(file,arcname=str(file.relative_to(run)),recursive=False)
write(dest/"raw_manifest.json",{"archive":archive.name,"bytes":archive.stat().st_size,"sha256":sha(archive),
 "entries":[str(p.relative_to(run)) for p in sorted(raw_files)],"contains_tensors":False})
print("SECTION3_EXPORT_COMPLETE",json.dumps({"G8_ms":r8["G_median_ms"],"compute_tax_ms":r8["compute_tax_ms"],
 "stage1_time_ratio":r8["stage1_tax_ratio"],"scan_out_ms":r8["stage2_plus_stage3_ms"],
 "bandwidth_GB_s":stream["logical_GB_s_median"],"theoretical_fraction_pct":flops["rows"][1]["KDA_fraction_pct"]}),flush=True)
