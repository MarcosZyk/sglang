"""Scientific figures, tables and a sealed portable evidence bundle. Docker only."""
from pathlib import Path
import hashlib,json,sys,tarfile
assert Path("/.dockerenv").exists()
ROOT=Path("/workspace");HERE=Path(__file__).resolve().parent;DEST=ROOT/"reports/kda_system/core_scaling_20261204"
d=json.loads((DEST/"summary.json").read_text());CFG=d["config"];rows=d["rows"]
sys.path.insert(0,str(ROOT/".cache/prefill_paper_plot_deps"))
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
metrics=[]
for phase in CFG["phases"]:
 metrics += [(phase,m) for m in (("kernel_ms","layer_ms","model_ms") if phase=="prefill" else ("kernel_ms","layer_ms"))]
r=lambda p,n,m:next(x for x in rows if x["workload"]==p and x["cores"]==n and x["metric"]==m)
figdir=DEST/"figures";figdir.mkdir(exist_ok=True)
names={"kernel_ms":"Kernel","layer_ms":"Decoder layer 1","model_ms":"Full model"}
for kind in ("gain","latency","scaling"):
 fig,axes=plt.subplots(1,len(metrics),figsize=(3.2*len(metrics),3.8),squeeze=False)
 for ax,(phase,metric) in zip(axes[0],metrics):
  rs=[r(phase,n,metric) for n in CFG["cores"]];xs=list(range(4))
  if kind=="gain":
   ys=[x["speedup"] for x in rs];lo=[x["speedup"]-x["process_min"] for x in rs];hi=[x["process_max"]-x["speedup"] for x in rs]
   ax.errorbar(xs,ys,yerr=[lo,hi],color="#256da8",capsize=3)
   for x,y,z in zip(xs,ys,rs):ax.plot(x,y,"o",color="#256da8",mfc="#256da8" if z["aa_pass"] else "white",ms=5)
   ax.set_ylabel("Speedup over baseline\nat the same core count");ax.axhline(1,color=".55",ls=":",lw=1)
  elif kind=="latency":
   for arm,label,color in (("baseline_ms","Baseline","#777777"),("candidate_ms","Candidate","#256da8")):
    ys=[x[arm] for x in rs];lo=[x[arm]-min(z[arm] for z in x["per_load"]) for x in rs];hi=[max(z[arm] for z in x["per_load"])-x[arm] for x in rs]
    ax.errorbar(xs,ys,yerr=[lo,hi],fmt="-o",label=label,color=color,capsize=3)
   ax.set_ylabel("Latency (ms)" if phase=="prefill" else "Batch latency per decode step (ms)")
   ax.legend(fontsize=8)
  else:
   ax.plot(xs,[x["baseline_vs32"] for x in rs],"-o",label="Baseline",color="#777777")
   ys=[x["candidate_vs32"] for x in rs]
   lo=[x["candidate_vs32"]-x["candidate_vs32_min"] for x in rs];hi=[x["candidate_vs32_max"]-x["candidate_vs32"] for x in rs]
   ax.errorbar(xs,ys,yerr=[lo,hi],fmt="-o",label="Candidate",color="#256da8",capsize=3)
   ax.plot(xs,[n/32 for n in CFG["cores"]],ls=":",color="#b88827",label="Ideal linear")
   ax.axhline(1,color=".55",ls=":",lw=1);ax.set_ylabel("Speedup over same arm at 32 cores");ax.legend(fontsize=8)
  if kind!="gain":
   cy=[x["candidate_ms"] if kind=="latency" else x["candidate_vs32"] for x in rs]
   for x,y,z in zip(xs,cy,rs):ax.plot(x,y,"o",color="#256da8",mfc="#256da8" if z["aa_pass"] else "white",ms=5,zorder=4)
  ax.set_title(phase.capitalize()+"\n"+names[metric],fontsize=11)
  ax.set_xticks(xs,[str(n) for n in CFG["cores"]]);ax.set_xlabel("Physical core budget")
  ax.grid(axis="y",alpha=.2);ax.spines[["top","right"]].set_visible(False)
 footer="B1. Prefill: 16K input / 1 output; G vs S3. Decode: 128 input / 64 output; Base vs FuseRow1."
 if kind=="gain":footer+="\nHollow = max A/A > 5%; bars = range across 3 model loads, not a confidence interval."
 elif kind=="scaling":footer+="\nIndependent loads per core; medians normalized within replicate block to 32 cores; bars = block range."
 else:footer+="\nMedians across 3 independent loads; bars = per-load median range, not a confidence interval; ms need not divide to paired speedup."
 if kind!="gain":footer+="\nHollow candidate marker = max A/A > 5%; affected cells remain diagnostic."
 fig.text(.5,.015,footer,ha="center",fontsize=8);fig.tight_layout(rect=(0,.12,1,1))
 for ext in ("pdf","svg","png"):fig.savefig(figdir/f"core_{kind}.{ext}",dpi=300,bbox_inches="tight")
 plt.close(fig)
lines=["# 固定负载的 CPU 核数扫描","",
"固定算法配置与输入，扫描32/48/64/80个物理核预算。全部项目程序、验证、统计及绘图在AMX Docker执行；Kimi-Linear-48B-A3B-Instruct、BF16、TP1。所有baseline与candidate均为同一AMX CPU上的实现；G表示GPU算法迁移到CPU的基线，不是GPU硬件时延。",
"",
"## 负载选择","",
"prefill选择此前64核下layer和model观测收益最高的B1/16384输入tokens，G→S3。S3固定C32/pv2/privateW8。16K输入由同一6843-token文本循环续接，全部input IDs与此前实验逐位相同。",
"",
"decode选择此前64核下layer观测收益最高的B1/128输入、64输出tokens，Base→FuseRow1；prefill固定S3。此前decode kernel最高是B2，但B1与B2之差小于已有A/A波动；本轮按完整layer收益选B1，选择后不根据新测量重新挑负载。",
"",
"这些是原64核数据中的观测最高值，原A/A未通过项仍是诊断，不宣称统计上确定的最佳负载。",
"",
"## 执行与计时","",
"每档核数三次独立模型加载，共12次主加载；每个replicate block随机排列四档加载顺序。Torch/OpenMP/MKL线程数与SGLang CPU集合在进程启动时固定；首次forward前核查实际worker映射并缓存，每次forward断言Torch线程数，不在model路径更改线程或亲和性。核查在model时钟之前，trace中的worker记录不表示每步重新现场探测；固定places的team重建验证另行保存。SGLang初始worker仍按CPU编号排序；显式OMP_PLACES使用同一顺序，OMP_PROC_BIND=true，OMP_THREAD_LIMIT=核数预算，避免OpenMP team缩扩后的新worker丢失绑定。OMP_WAIT_POLICY仍保持原实验的unset/runtime default。",
"",
"每个核数、phase、arm预热两轮后，各执行三组baseline/candidate/baseline。所有主计时区间的持久workspace扩容计数为零：检查head/cw64 growth、pool misses、decode packs/workspace，不等同于所有malloc为零；decode prompt的EXTEND不在纯DECODE计时区间。只有线程数与对应CPU集合变化，native KDA代码、C/pv/W、输入、模型权重、MoE和容量设置固定；32/48/64/80均新测，没有拼接此前64核毫秒。",
"",
"prefill kernel为选定layer1 recurrence core；layer为完整decoder layer1，含投影、norm、残差、MoE；model为同步完整model.forward。单次EXTEND、prefix=0、输出首token，无DECODE。",
"",
"decode kernel为完整融合decode算子（conv/prepare/recurrence/gated norm及同步dispatch，排除投影），recurrence-only仍N/A；layer为同一decoder layer1。每请求63次纯DECODE，表中ms除以63给每步batch时延。",
"",
"同核数配对加速：每加载三组比值取中位数，再跨三加载取几何平均。绝对ms独立取进程内中位数及跨加载中位数。对32核的扩展比：在同一个replicate block内，32核独立加载的同arm中位数除以该核数独立加载的中位数，再跨三个block取GM；它是跨进程、跨核数归一化，不是同核数A/C/A比值。范围为三个block的min/max，不是置信区间。",
"",
"## 主结果","",
"prefill的candidate kernel从32/48核的约35ms降到64/80核的约18.6ms，拐点符合两核team一次覆盖32个head的调度边界；80核没有继续缩短这一kernel。完整layer/model在80核仍更快，额外收益来自完整模型的综合执行，不能全部归因于KDA。",
"",
"decode的candidate kernel观测最快在32核，48/64/80核未继续降时延。80核的同核数baseline→candidate比值更大，并不代表80核绝对更快：该核数下baseline本身也更慢。OMP区域规模和有任务worker的CPU分布同时变化，本轮没有PMU数据分离各因素。",
"",
"以下为观测汇总；A/A未通过的单元只作诊断，相关标记和限制保留。",
"",
"|Phase|核数|层次|Baseline ms|Candidate ms|同核数配对×|Candidate相对32核×|最大A/A|≤5%|",
"|---|---:|---|---:|---:|---:|---:|---:|---|"]
for phase in CFG["phases"]:
 for n in CFG["cores"]:
  for pp,metric in metrics:
   if pp!=phase:continue
   z=r(phase,n,metric)
   lines.append(f'|{phase}|{n}|{names[metric]}|{z["baseline_ms"]:.6f}|{z["candidate_ms"]:.6f}|{z["speedup"]:.4f}|{z["candidate_vs32"]:.4f}|{z["aa_max"]:.1%}|{"通过" if z["aa_pass"] else "未通过"}|')
lines += ["", "## 绝对时延的观测最佳点", "", "|Phase|层次|观测最快核数|Candidate ms|64→80时延降低|64→80同block缩放范围|", "|---|---|---:|---:|---:|---:|"]
for phase,metric in metrics:
 z=min((r(phase,n,metric) for n in CFG["cores"]),key=lambda x:x["candidate_ms"]);a=r(phase,64,metric);b=r(phase,80,metric)
 block=[next(x for x in a["per_load"] if x["seed"]==s)["candidate_ms"]/next(x for x in b["per_load"] if x["seed"]==s)["candidate_ms"] for s in CFG["seeds"]]
 lines.append(f'|{phase}|{names[metric]}|{z["cores"]}|{z["candidate_ms"]:.6f}|{1-b["candidate_ms"]/a["candidate_ms"]:.1%}|{min(block):.3f}–{max(block):.3f}×|')
lines += ["", "观测最快按独立汇总candidate毫秒选择；64→80缩放按同replicate block配对，范围不是置信区间。以下A/A与未隔离负载限制仍适用，尤其不能把很小的差异认定为确定的最优核数。", "",f'共{len(rows)}个phase×核数×指标单元，**{d["aa_failed_cells"]}个未通过最大A/A≤5%**。失败单元只作诊断；特别是小幅layer/model变化不能据此认定稳定有效。CPU集合固定且worker绑定已核查，但本机没有CPU隔离，pipeline lock不排除其他host负载。',"",
"## 扩展边界解释","",
"B1/H32的S3有64个value任务；32核时每个两核team处理两个head，48核仍有八个team处理两个head，64核可一次覆盖。若假设每个head成本相同且忽略同步、缓存与频率变化，T_KDA(P)≈ceil(32/floor(P/2))×T_head，预测相对32核的理想加速是1/1/2/2倍，而不是按核数1/1.5/2/2.5倍线性扩展。80核仍只有64个value任务，且原实现按cpu/40域及CPU编号排序后分派head owner；额外16个worker仍进入OpenMP区域参加初始化和入口/出口同步，但不执行head消费任务。因此预算80不是80个有任务的value worker。",
"",
"FuseRow1的B1只有32个whole-head任务。32核已能覆盖，48/64/80增加的worker主要服务投影、MoE及其他layer计算，kernel本身仍有32个head任务。Base的BV32 recurrence则有128个分片任务，因此两条路径对核数的亲和性不同，同核数设计收益会随核数变化。",
"",
"以上为原代码任务几何的解释，不是PMU利用率或DRAM带宽测量，也不把所有layer/model变化归给KDA。CPU预算变化还会改变活跃worker在cpu/40域中的分布：例如FuseRow1首32个worker从32核预算的11/11/10变成80核预算的27/5/0；这些是研究分组，本机OS只有一个NUMA节点。具体调度见源码目录SCHEDULE_CN.md。运行依赖快照保存原native实现与SHA。",
"",
"## 核查与交付","",
f'本轮{d["main_requests"]}个主请求，{d["main_pairs"]}组A/C/A，{d["prefill_forwards"]}次prefill主forward、{d["decode_forwards"]}次纯decode主forward。输出IDs在同phase的全部arm、核数及主加载之间一致；相同输入SHA、实际worker数量和唯一物理核、原始时钟复算均核查通过。',
"",
"pool_recreation_validation.json记录了四档team缩小再恢复的对照：手动绑定在重建后丢失CPU映射，固定OMP_PLACES四档全部通过；48/80完整服务随后核查。早期32/64静态pilot用于preflight，所有正式测量统一使用最终places配置。真实捕获prefill输入在四档核数下G/S3各自逐位一致，跨算法按原NRMS<3%口径通过；B1连续64步decode在normal/safe gate与FP32/BF16 history下跨核数逐位一致。数值与绑定记录见numerical_validation.json、binding_validation.json。",
"",
"[数据CSV](core_scaling.csv) · [原始配对](paired.json) · [收益图](figures/core_gain.pdf) · [绝对时延图](figures/core_latency.pdf) · [相对32核扩展图](figures/core_scaling.pdf) · [核查](publication_check.json)。原始status、input IDs、layer/model traces、日志及IPC清理记录一并保存。captures/*.pt留在服务器，仅保存SHA。"]
(DEST/"REPORT_CN.md").write_text("\n".join(lines)+"\n")
tex=["% Core budget sweep. Failed A/A cells are diagnostic.", "\\begin{tabular}{lrlrrrr}","\\hline","Phase & Cores & Metric & Base ms & Candidate ms & Paired $\\times$ & Candidate / 32 cores \\\\","\\hline"]
for z in rows:tex.append(f'{z["workload"]} & {z["cores"]} & {z["metric"].replace("_"," ")} & {z["baseline_ms"]:.4f} & {z["candidate_ms"]:.4f} & {z["speedup"]:.3f} & {z["candidate_vs32"]:.3f} \\\\')
tex += ["\\hline","\\end{tabular}"]
(DEST/"core_table.tex").write_text("\n".join(tex)+"\n")
sha=lambda p:hashlib.sha256(p.read_bytes()).hexdigest()
files=[p for p in sorted(DEST.rglob("*")) if p.is_file() and p.suffix!=".pt" and p.name!="evidence_manifest.json"]
manifest=[{"path":str(p.relative_to(DEST)),"bytes":p.stat().st_size,"sha256":sha(p)} for p in files]
(DEST/"evidence_manifest.json").write_text(json.dumps(manifest,indent=2)+"\n")
build=ROOT/".cache/experiment_build/core_scaling_20261204";archive=build/"core_scaling_delivery.tar.gz";prefix=Path("research/kda_system/core_scaling_20261204")
sourcefiles=[p for p in sorted(HERE.rglob("*")) if p.is_file() and "__pycache__" not in p.parts and "evidence" not in p.relative_to(HERE).parts and p.suffix not in (".so",".pyc",".o")]
with tarfile.open(archive,"w:gz") as tar:
 for p in sourcefiles:tar.add(p,arcname=str(prefix/p.relative_to(HERE)))
 for p in files+[DEST/"evidence_manifest.json"]:tar.add(p,arcname=str(prefix/"evidence"/p.relative_to(DEST)))
receipt={"complete":True,"archive":str(archive),"bytes":archive.stat().st_size,"sha256":sha(archive),
 "source_files":len(sourcefiles),"evidence_files":len(files)+1,"main_requests":d["main_requests"],"aa_failed_cells":d["aa_failed_cells"]}
(build/"delivery_receipt.json").write_text(json.dumps(receipt,indent=2)+"\n")
print("CORE_DELIVERY_COMPLETE",json.dumps(receipt),flush=True)
