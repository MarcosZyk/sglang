"""Write a report using this matrix only, with every statistical/numerical limit."""
from pathlib import Path
import json,statistics,math
assert Path("/.dockerenv").exists()
import runpy
runpy.run_path(str(Path(__file__).resolve().with_name("explain_results.py")))
runpy.run_path(str(Path(__file__).resolve().with_name("export_paper_tables.py")))
ROOT=Path("/workspace");HERE=Path(__file__).resolve().parent
DEST=ROOT/"reports/kda_system/prefill_paper_20261203"
d=json.loads((DEST/"summary.json").read_text());v=json.loads((DEST/"capture_validation.json").read_text())
assert d["complete"] and v["complete"]
cfg=d["config"];rows=d["rows"]
metrics=[("prefill_kernel_ms","kernel"),("prefill_layer_ms","layer"),("model_prefill_ms","model"),("e2e_prefill_ms","TTFT")]
def get(L,b,c,m):return next(r for r in rows if (r["length"],r["baseline"],r["candidate"],r["metric"])==(L,b,c,m))
text="""# 固定核数的 Prefill 长度扫描与同负载消融

本实验在AMX CPU上对完整Kimi-Linear-48B-A3B-Instruct模型实际运行prefill。G是GPU-dataflow的CPU迁移基线，S3是已完成缓冲复用的C32/pv2/privateW8候选；这里没有GPU硬件计时。完整三层收益均取同一次请求，kernel为选定decoder layer1 recurrence core；layer为该decoder层inclusive墙钟，含attention、norm、残差和MoE；model为完整同步model.forward墙钟。TTFT（项目七指标中的e2e-prefill）单独报告，包含调度、采样和传输。decode-kernel、decode-KDA-layer、e2e-decode为N/A，因为本次只生成首token，没有DECODE forward；e2e-total不作为本次prefill主指标，客户端完成时钟仍逐请求保留在elapsed_ms。

## 冻结负载

"""
text+=f"- {cfg['cores']}个物理核，使用固定CPU列表并在实际模型进程逐worker核对；B=1，输入{cfg['lengths']} tokens。\n"
text+="""- 关闭SGLang chunked prefill，每个请求严格一次EXTEND，prefix=0，实际tokens=L；输出1 token，没有DECODE forward。禁用radix cache，cached_tokens=0。
- 采用同一已记录的6843-token ServeGen文本序列：短输入取前缀，长输入按原序列去掉首token后循环续接。它是受控长度扫描，超过6843的输入不是独立的自然长文档。每个长度全部arm的input IDs逐位相同。
- 3次独立模型加载，每次全部长度/variant先预热两轮，再按seed随机化长度和对照的执行顺序。各对照执行3组A/C/A；不丢弃慢样本，不从pilot或其它研究拼接数据。
- 模型权重、MoE/GEMM路径、卷积、输出norm、CPU列表和工作区上限在所有arm相同；允许32K单次forward所需的MoE/激活容量调整属于公共设置。
- 所有arm保持64线程和相同CPU集合。B1/H32的S1/S2/S64有32个head-owner core任务；S3有64个value任务。中间消融的活跃计算任务数不同，固定亲和性不意味着64核处处满载。
- 原生kernel实现保持冻结；新dispatch wrapper仅新增S64对照与命名空间。OpenMP等待策略保留原服务运行时默认值，并在实际worker记录中保存。

## G→S3 主收益

每组先以两个baseline平均除candidate，进程内取三组比值中位数，再对三个独立加载取几何平均。绝对时延分别为进程内中位数的跨进程中位数，所以表中两个毫秒数直接相除不一定等于配对比值。进程范围是min/max，不是置信区间。

|输入|层次|G ms|S3 ms|配对×|3加载范围|最大A/A|≤5%|
|---:|---|---:|---:|---:|---|---:|---|
"""
for L in cfg["lengths"]:
 for m,label in metrics:
  r=get(L,"G","S3",m)
  text+=f"|{L}|{label}|{r['baseline_ms']:.4f}|{r['candidate_ms']:.4f}|{r['speedup']:.4f}|{r['process_min']:.4f}–{r['process_max']:.4f}|{r['aa_max']:.1%}|{'通过' if r['aa_pass'] else '未通过'}|\n"
text+="\n完整六长度矩阵等权GM："+ "，".join(f"{label} {d['matrix_gm'][m]:.4f}×" for m,label in metrics)+"。它不对应任何线上长度分布。\n"
text+="""\n## 相同负载的三步消融

G→S1：head-owned直接三角求解/即时readout和state更新，含C64→C32及相应微内核替换。
S1→S2：固定C32/pv1，仅W1→W8，准备后连续消费；没有异步生产/消费重叠。consume内的state打包、衰减和更新仍按chunk执行，W不减少逻辑state访问次数；它减少相邻消费之间的preparation缓存干扰。因此本轮只能讨论缓存局部性改善，不能宣称state I/O字节数除以W。
S2→S3：固定C32/W8，value宽128拆为两个R64 worker，各自重复preparation。
G→S64和S64→S1是同C64算法/实现对照及chunk大小对照，用于约束第一步的设计叙述。不能把不同对照的GM相乘重造总收益。

|输入|对照|kernel × / A/A|layer × / A/A|model × / A/A|TTFT × / A/A|
|---:|---|---|---|---|---|
"""
for L in cfg["lengths"]:
 for b,c in cfg["contrasts"]:
  rs=[get(L,b,c,m) for m,_ in metrics]
  text+=f"|{L}|{b}→{c}|"+ "|".join(f"{r['speedup']:.4f} / {r['aa_max']:.1%}" for r in rs)+"|\n"
text+="\n三步消融的六长度等权观测GM（括号为通过A/A门槛的长度数/6）；分别配对测量，不能相乘推导总收益：\n\n"
text+="|对照|kernel GM / 通过数|layer GM / 通过数|model GM / 通过数|TTFT GM / 通过数|\n"
text+="|---|---|---|---|---|\n"
for b,c in (("G","S1"),("S1","S2"),("S2","S3")):
 cells=[]
 for m,_ in metrics:
  rs=[get(L,b,c,m) for L in cfg["lengths"]]
  g=math.exp(statistics.mean(math.log(r["speedup"]) for r in rs))
  cells.append(f"{g:.4f}× ({sum(r['aa_pass'] for r in rs)}/6)")
 text+=f"|{b}→{c}|"+"|".join(cells)+"|\n"
components=json.loads((DEST/"model_components.json").read_text())
text+="\n## kernel 收益向 model 传递的实测边界\n\n"
text+="这里直接累加同一次 model.forward 中20次 KDA operator 的实际墙钟，包含prepare、短卷积、gate、recurrence和gated norm；没有用layer1时钟乘20。剩余时钟为model减上述实际累加，包含投影、MoE、full attention和其它工作。下表的节省毫秒数来自逐组相减后汇总，不能用展示的独立中位数重新相减。\n\n"
text+="|输入|G中KDA operator占比|operator节省ms|model节省ms|其余工作节省ms|model实测×|保持G其余工作时的描述性预测×|\n"
text+="|---:|---:|---:|---:|---:|---:|---:|\n"
for r in components["rows"]:
 text+=f"|{r['length']}|{r['baseline_graph_fraction']:.1%}|{r['graph_saved_ms']:.3f}|{r['model_saved_ms']:.3f}|{r['residual_saved_ms']:.3f}|{r['observed_model_speedup']:.4f}|{r['graph_only_predicted_speedup']:.4f}|\n"
text+="\n预测只是把同组baseline的其余工作时间固定后的代数分解，不是另外运行的core-only反事实。其余工作节省为负表示它在candidate侧更慢；跨算法hidden值、MoE routing以及共享机器噪声均可能影响这一项，不能直接归因给recurrence优化。原始配对分解保存在model_components.json。\n"
text+="""\n## 验证与数据适用范围

"""
text+=f"主测量共{d['model_loads']}次模型加载、{d['main_requests']}请求、{d['main_requests']//3}组A/C/A。每个请求的实际EXTEND几何、model worker CPU、counter变化、输出IDs和layer/model原始trace均保存。\n\n"
text+=f"真实layer1捕获输入的{v['count']}条比较通过：每个长度G/S1/S2/S3与冻结three-step路径逐位一致，S1/S2/S3跨配置逐位一致；G↔S1/S64按既有NRMS<3%口径校验，逐项误差保留。这是同输入数值验证，不等价于跨算法所有hidden tensor和MoE routing逐位一致。\n\n"
cross=[r for r in v["records"] if r["reference"]=="G_cross_algorithm"]
text+=f"跨算法最大output NRMS {max(r['errors'][0]['nrms'] for r in cross):.8g}；最大活动state NRMS {max(r['errors'][2]['nrms'] for r in cross):.8g}。\n\n"
if (DEST/"startup_recovery.json").exists():
 recovery=json.loads((DEST/"startup_recovery.json").read_text())
 text+="第三次加载首次启动时，容器/dev/shm被遗留DeepSpeed通信段占满，SGLang load snapshot创建触发SIGBUS；该尝试没有warmup或main样本。确认本次4段已无进程持有后清理，并按原配置重新加载第三批。失败status/server.log和startup_recovery.json完整保存；前两批及所有慢样本保留。\n\n"
text+="各加载输出parity：\n\n```json\n"+json.dumps(d["parity"],ensure_ascii=False,indent=2)+"\n```\n"
failed=[r for r in rows if r["baseline"]=="G" and r["candidate"]=="S3" and not r["aa_pass"]]
text+=f"\n主对照24个长度×指标单元中，{len(failed)}个未通过最大A/A≤5%门槛。未通过项只能作为诊断，不能将方向一致的比值称作正式验收结果。kernel改善不会自动同幅传递到layer/model；模型还实际执行投影、MoE、full attention等工作。跨算法模型收益是完整实现的观测差异，不将其它模块的波动全部归给KDA core。\n"
text+="""\n## 图表与复现

[三层speedup](figures/prefill_speedup.pdf) · [绝对latency](figures/prefill_latency.pdf) · [同负载消融](figures/prefill_ablation.pdf)。同名SVG/300dpi PNG一并保存；空心点表示A/A未达5%，误差条为三次加载范围。

prefill_main.csv、ablation.csv、all_contrasts.csv和summary.json可复算全部主表。captures/*.pt保留在AMX服务器，体积大不进Git；文件SHA写入capture_validation.json。输入IDs、模型revision、Docker image、source/native SHA与启动参数保存在各status及publication receipt。

全部程序、构建、验证、统计和绘图都在Docker。host脚本持pipeline lock并暂停/恢复amx-explore；固定亲和性不等于独占CPU。入口build.py、run_pilot_host.sh、validate_captures.py、run_main_host.sh、analyze.py、plots.py、publication_check.py。这是opt-in研究路由。
"""
(DEST/"REPORT_CN.md").write_text(text)
print("PAPER_REPORT_COMPLETE",DEST/"REPORT_CN.md",flush=True)
