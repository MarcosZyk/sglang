"""Render the two-level decode experiment and seal its delivery. Docker only."""
from pathlib import Path
import hashlib,json,statistics,math,sys,tarfile,datetime
assert Path("/.dockerenv").exists()
ROOT=Path("/workspace");HERE=Path(__file__).resolve().parent;DEST=ROOT/"reports/kda_system/decode_paper_20261203"
sys.path.insert(0,str(ROOT/".cache/prefill_paper_plot_deps"))
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
d=json.loads((DEST/"summary.json").read_text());rows=d["rows"]
r=lambda B,m:next(x for x in rows if x["B"]==B and x["metric"]==m)
figdir=DEST/"figures";figdir.mkdir(exist_ok=True)
fig,axes=plt.subplots(1,2,figsize=(9.5,3.5))
for ax,metric,title in zip(axes,("kernel","layer"),("Complete KDA decode operator","Decoder layer 1")):
 rs=[r(B,metric) for B in (1,2,4,8,16)]
 xs=list(range(5));ys=[x["speedup"] for x in rs]
 low=[x["speedup"]-x["process_min"] for x in rs];high=[x["process_max"]-x["speedup"] for x in rs]
 ax.errorbar(xs,ys,yerr=[low,high],fmt="-",color="#256da8",capsize=3,lw=1.6)
 for x,y,z in zip(xs,ys,rs):ax.plot(x,y,"o",color="#256da8",mfc="#256da8" if z["aa_pass"] else "white",ms=5)
 ax.axhline(1,color=".55",ls=":",lw=1);ax.set_xticks(xs,["1","2","4","8","16"])
 ax.set_xlabel("Decode batch");ax.set_ylabel("Paired speedup");ax.set_title(title);ax.grid(axis="y",alpha=.2)
 ax.spines[["top","right"]].set_visible(False)
fig.text(.5,.015,"FuseRow1 vs repaired Base; 64 physical cores; 128 input / 64 output tokens.\nBars: range across 3 loads. Hollow: max A/A > 5%. Kernel includes conv, preparation, recurrence and norm.",ha="center",fontsize=8)
fig.tight_layout(rect=(0,.12,1,1))
for ext in ("pdf","svg","png"):fig.savefig(figdir/f"decode_speedup.{ext}",dpi=300,bbox_inches="tight")
plt.close(fig)
lines=["# Decode 论文实验：完整融合算子与 decoder layer",
"",
"固定64个物理核预算和同一CPU集合，Kimi-Linear-48B-A3B-Instruct、BF16、TP1；batch扫描1/2/4/8/16。所有程序、测量、验证、统计和绘图在AMX Docker中运行。",
"",
"只比较修复后的GPU三阶段CPU迁移基线Base与最终whole-head方案FuseRow1。本轮没有优化步骤消融或model/E2E收益表。旧实验及其消融数据保持独立归档。",
"",
"## 计时边界",
"",
"kernel在本报告专指完整KDA decode融合算子：short-conv/SiLU、gate/beta/QK归一化、recurrence/state更新/readout、gated RMSNorm，含同步调用端dispatch，排除输入/输出投影。Base的三个阶段与FuseRow1的单入口取相同完整边界。它与METRIC_CONTRACT中的recurrence-only decode-kernel不同，后者仍为N/A，不能直接混用分母。",
"",
"layer是实际SGLang decoder layer1的inclusive同步forward，包含attention/projections、残差/norm和MoE。kernel/layer从同一请求的63次纯DECODE forward取数；主表除以63得到每步batch时延，不除以batch，也不是单token摊销时延。",
"",
"## 负载与配对",
"",
"每请求使用固定128 input IDs，生成64 tokens；首token来自prefill，其余63步实际batch=B、tokens=B，没有mixed decode。所有arm共享此前S3 prefill、模型权重、MoE/投影实现与容量设置。禁用请求缓存，cached_tokens=0。",
"",
"三次独立模型加载；每次先对所有batch/arm预热两轮（各8输出tokens），再随机化batch与重复次序，各batch运行3组Base/FuseRow1/Base。共135主cohort、837请求、45配对组、8505次选定层decode forward。8输出tokens的pilot与所有warmup不进入主统计。",
"",
"每加载内取三组配对比值的中位数，再跨三个加载取几何平均。绝对毫秒独立取进程内中位数及跨加载中位数，因此展示的毫秒相除不要求等于配对比值。误差条是三加载min/max，不是置信区间；保留全部慢样本。",
"",
"64核是相同预算：B1有32个whole-head owner，B≥2有足够head任务使用64 workers。CPU亲和性没有隔离同机其他工作负载；等待策略见publication_check.json中的实际worker记录。",
"",
"## 主结果",
"",
"|Batch|Base kernel µs/步|Fuse kernel µs/步|Kernel ×|Base layer ms/步|Fuse layer ms/步|Layer ×|最大A/A kernel / layer|",
"|---:|---:|---:|---:|---:|---:|---:|---|"]
for B in (1,2,4,8,16):
 k=r(B,"kernel");l=r(B,"layer")
 lines.append(f'|{B}|{k["baseline_ms_per_step"]*1000:.3f}|{k["candidate_ms_per_step"]*1000:.3f}|{k["speedup"]:.4f}|{l["baseline_ms_per_step"]:.6f}|{l["candidate_ms_per_step"]:.6f}|{l["speedup"]:.4f}|{k["aa_max"]:.1%} / {l["aa_max"]:.1%}|')
lines += ["",f'五batch等权观测几何平均：kernel **{d["kernel_gm"]:.4f}×**，layer **{d["layer_gm"]:.4f}×**。该汇总不对应线上batch分布。',
"",f'10个batch×指标单元中 **{d["aa_failed_cells"]}个未通过最大A/A≤5%门槛**；未通过单元仅作诊断，不能作为正式验收收益，也不能以微小layer变化证明稳定有效。',
"","|Batch|基线kernel占layer|候选kernel占layer|Kernel三加载范围|Layer三加载范围|",
"|---:|---:|---:|---|---|"]
for B in (1,2,4,8,16):
 k=r(B,"kernel");l=r(B,"layer")
 lines.append(f'|{B}|{k["baseline_kernel_share"]:.1%}|{k["candidate_kernel_share"]:.1%}|{k["process_min"]:.4f}–{k["process_max"]:.4f}|{l["process_min"]:.4f}–{l["process_max"]:.4f}|')
lines += ["",
"占比使用同一配对组中完整decode算子与同次layer时钟直接相除，随后分别汇总。layer其余工作包括投影、MoE等；不能将这些模块的波动全部归因于decode优化。",
"",
"## 正确性与来源",
"",
"本轮Base/FuseRow1连续64步的60组数值比较通过（3种子×5batch×normal/safe gate×FP32/BF16 conv history），输出NRMS<2e-3、state NRMS<2e-6，conv history逐位一致。原实现冻结的687条分支/独立FP64验证作为此前证据另存，不重复计入本轮比较。旧Legacy严格连续对照的2项舍入失败不属于本轮Base分母，也没有改写成全通过。",
"",
"主请求全部64输出token IDs一致；源文件/native SHA、同输入SHA、实际decode几何、64个唯一物理核及steady decode workspace零增长核查通过。各加载完成后仅清理该加载新建且已无人打开/映射的DeepSpeed IPC段，审计在各serving目录的ipc_cleanup.json中。",
"",
"[数据CSV](decode_main.csv) · [原始配对](paired.json) · [核查记录](publication_check.json) · [64步数值](validation_64step.json) · [收益图](figures/decode_speedup.pdf)。源代码入口和复现说明见../README_CN.md。"]
(DEST/"REPORT_CN.md").write_text("\n".join(lines)+"\n")
tex=["% kernel = complete fused decode operator; recurrence-only remains N/A.",
 "% Observed ratios; A/A failures are explicitly preserved.",
 "\\begin{tabular}{rrrrrrr}","\\hline","Batch & Base kernel ($\\mu$s) & Fuse kernel ($\\mu$s) & Kernel $\\times$ & Base layer (ms) & Fuse layer (ms) & Layer $\\times$ \\\\","\\hline"]
for B in (1,2,4,8,16):
 k=r(B,"kernel");l=r(B,"layer")
 tex.append(f'{B} & {k["baseline_ms_per_step"]*1000:.3f} & {k["candidate_ms_per_step"]*1000:.3f} & {k["speedup"]:.3f} & {l["baseline_ms_per_step"]:.4f} & {l["candidate_ms_per_step"]:.4f} & {l["speedup"]:.3f} \\\\')
tex += ["\\hline","\\end{tabular}"]
(DEST/"decode_main_table.tex").write_text("\n".join(tex)+"\n")
old=ROOT/"reports/kda_system/decode_custom_20261202"
(DEST/"prior_numeric").mkdir(exist_ok=True)
for seed in (31,32,33):(DEST/f"prior_numeric/validation_{seed}.json").write_bytes((old/f"validation_{seed}.json").read_bytes())
(DEST/"input_ids.json").write_bytes((old/"frozen_inputs/input_ids.json").read_bytes())
ids=json.loads((DEST/"input_ids.json").read_text())
assert hashlib.sha256(json.dumps(ids).encode()).hexdigest()==d["input_sha256"]
manifest=[{"path":str(p.relative_to(DEST)),"bytes":p.stat().st_size,"sha256":hashlib.sha256(p.read_bytes()).hexdigest()} for p in sorted(DEST.rglob("*")) if p.is_file() and p.name!="evidence_manifest.json"]
(DEST/"evidence_manifest.json").write_text(json.dumps(manifest,indent=2)+"\n")
build=ROOT/".cache/experiment_build/decode_paper_20261203";build.mkdir(parents=True,exist_ok=True)
archive=build/"decode_paper_delivery.tar.gz";prefix=Path("research/kda_system/decode_paper_20261203")
with tarfile.open(archive,"w:gz") as tar:
 for p in sorted(HERE.rglob("*")):
  if p.is_file() and "__pycache__" not in p.parts and p.suffix not in (".so",".o",".pyc"):
   tar.add(p,arcname=str(prefix/p.relative_to(HERE)))
 for p in sorted(DEST.rglob("*")):
  if p.is_file():tar.add(p,arcname=str(prefix/"evidence"/p.relative_to(DEST)))
receipt={"complete":True,"bytes":archive.stat().st_size,"sha256":hashlib.sha256(archive.read_bytes()).hexdigest(),
 "archive":str(archive),"source_files":sum(p.is_file() and "__pycache__" not in p.parts for p in HERE.rglob("*")),
 "evidence_files":len(manifest)+1,"loads":3,"cohorts":135,"requests":837,"aa_failed_cells":d["aa_failed_cells"]}
(build/"delivery_receipt.json").write_text(json.dumps(receipt,indent=2)+"\n")
print("DECODE_PAPER_DELIVERY",json.dumps(receipt),flush=True)
