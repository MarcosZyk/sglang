"""Write results from collected evidence; never infer missing serving metrics."""
from pathlib import Path
import json,statistics,math,datetime
assert Path("/.dockerenv").exists()
ROOT=Path("/workspace");HERE=Path(__file__).resolve().parent;DEST=ROOT/"reports/kda_system/decode_custom_20261202"
d=json.loads((DEST/"summary.json").read_text())
gm=lambda a:math.exp(statistics.mean(math.log(x) for x in a))
text="""# AMX KDA Decode 修复与定制方案验证

这次研究将旧迁移实现的工程问题、GPU 三阶段 CPU 基线和 CPU 定制设计分别计量。旧实现仅作为历史诊断分母；定制收益使用修复后的 D-Base 分母。所有构建、验证、分析与测量均在 amx-a3b-bench Docker 内完成。

## 已完成的实现

旧路径的主要问题是：小 batch short-conv 强制串行、逐步 capture_history 堆拷贝、额外 SiLU/BF16 eager 阶段，以及 gate/beta 和输出 norm 拆成多个 eager ATen 算子。D-Base 将这些修复为三个 AVX-512 并行阶段，预缓存层常量并复用输出；这部分是迁移工程修复，不计入 D1/D2 的设计加速。


- D-Base / Base：AVX-512 4-tap short conv + SiLU + 原地 history 更新；BV32 四分片的融合 gate/beta/QK norm/2D tile recurrence；head RMSNorm + sigmoid gate。保留三次 OpenMP 并行区。
- Row1 / Row2：保留三阶段及相同 BV32 grid，仅将状态更新改为一行/双行寄存器驻留。
- Alg1 / Alg2：同样保持三阶段，叠加 algebra readout，单独比较 unroll1/2。
- FuseRow1 / FuseAlg2：一个并行区按完整 head 分派，conv→prepare→recurrence→norm；不使用 head 内同步，消除 BV32 的四次 preparation 重复。
- Team64：仅 B1，RV64 两核共享一次 preparation，通过 head 局部 ready 信号与平方和交换完成 norm。它是同步对照，不等同于无内部同步的整颗 head 融合。
- FuseNoRound：保留 conv 的 BF16，去掉 core 输出 BF16 的数值诊断，未作为 serving 候选。

conv/core/output 和索引 workspace 由调用端复用，层常量按 tensor identity、version、shape、stride、dtype 缓存。工作线程 scratch 为固定、对齐的栈数组。可选 profile 关闭时不分配时钟 tensor。Torch profiler 的 4×32 次热调用均只有 custom forward 事件，0 新 Torch 张量分配；这不涵盖 Python/C10 参数封装的普通 malloc。适用范围是同步 A3B CPU B1..16/H32/D128、4-tap SiLU conv、BF16投影和 FP32 recurrent state；不覆盖 mixed/target_verify/backward。

## 对线上理论说明的校正

1. 当前 checkout 的 KDA GPU 实际入口为 kda_triton.py → fused_sigmoid_gating_recurrent.py；fused_recurrent.py 的 packed decode 是另一个 GDR 路径。KDA channel gate、FP32 sigmoid beta 与 BV32 三阶段逻辑以实际 KDA 源码为准。safe gate 是 CPU 扩展验证。
2. 这台机器只有一个 OS NUMA node、120物理核；用户的三个物理域不能直接当作三个 NUMA nodes。当前无法做跨 OS NUMA node 的 placement 对照，也没有 PMU DRAM byte 证据。
3. L3 aggregate 504MiB。每个冷样本先恢复 state，再遍历1152MiB buffer，最后对state、conv history、投影与常量执行clflushopt/sfence。512MiB不满足超过2倍L3的要求。
4. GPU 寄存器由线程/warp分担，SM 256KiB不能直接当作单线程可用寄存器。是否存在 CPU live-state spill 需要检查实际编译代码，寄存器容量对比只是设计动机。
5. 单次调用内所有候选和基线的 FP32 state 最低读取+写回字节相同。D2省的是CPU tile scratch遍历和依赖，不是再次消灭整个state的DRAM读写。表内GB/s是最低逻辑字节/完整算子时间，不能称为PMU实测DRAM带宽。
6. 测量按PASSIVE与ACTIVE OpenMP等待策略分开；三阶段唤醒成本可放大垂直融合收益。主serving保留冻结启动配置，其实际环境与回放策略分别记录。

## 数值验证

"""
vals=[json.loads(p.read_text()) for p in sorted(DEST.glob("validation_*.json"))]
records=[r for x in vals for r in x["records"]]
text+=f"{len(vals)}个独立随机种子，共{len(records)}条比较记录。每个B1/2/4/8/16×normal/safe×FP32/BF16 conv state，在所有配置上执行连续32步；含非连续投影视图、可选bias/weight、非零续接state、inactive slot、极值gate和非法/重复slot。\n\n"
for label,pred in (("D-Base→定制配置",lambda r:r["name"] not in ("FP64_32step","Legacy_active_1step","FuseNoRound")),
 ("D-Base→旧实现",lambda r:r["name"]=="Legacy_active_1step"),("D-Base→FP64 oracle",lambda r:r["name"]=="FP64_32step")):
 rs=[r for r in records if pred(r)]
 if rs:text+=f"- {label}：output最大normalized RMS {max(r['output_vs_base']['nrms'] for r in rs):.8g}；state最大normalized RMS {max(r['state_vs_base']['nrms'] for r in rs):.8g}。\n"
chains=[json.loads(p.read_text()) for p in sorted(DEST.glob("legacy_chain_*.json"))]
if chains:
 cr=[r for x in chains for r in x["records"]]
 text+=f"\n补充旧实现连续32步对照：{len(chains)}个种子、{len(cr)}组active序列，逐步比较共{sum(r['steps'] for r in cr)}次；全部通过={all(x['all_pass'] for x in chains)}。output最大normalized RMS {max(r['output_nrms_max'] for r in cr):.8g}，state最大normalized RMS {max(r['state_nrms_max'] for r in cr):.8g}，conv history逐位一致={all(r['conv_bitwise'] for r in cr)}。上面的旧实现行是另存的一步对照，不能与此连续链混作同一记录。\n"
rounding_path=DEST/"legacy_rounding_diagnostic.json"
if rounding_path.exists():
 rd=json.loads(rounding_path.read_text())
 failures=[dict(seed=x["seed"],**r) for x in chains for r in x["records"] if not r["pass"]]
 text+=f"\n旧实现严格连续链阈值未全部通过：{len(failures)}/{sum(x['count'] for x in chains)}组失败，均为safe/FP32 conv history；最大state NRMS {rd['original_state_nrms_max']:.8g}。保持原阈值和失败返回码，不将这部分写成全通过。seed31/B16隔离中，第2/3步各有2个conv BF16元素不同；只把新conv输出送入旧gate/递推后，32步最大state NRMS降为{rd['matched_conv_state_nrms_max']:.8g}。这定位到conv BF16舍入差异，未发现递推公式错误；FP64 SiLU值及两侧BF16 midpoint逐项保存在legacy_rounding_diagnostic.json。新基线与定制候选仍通过上面的独立FP64及连续32步对照；真实serving使用normal gate。\n"
text+="""\nFP64 oracle独立实现conv与递推，并显式保留两处Torch BF16转换边界（double转BF16内部先转FP32，极靠近midpoint时存在双重舍入）；FP64/FP32跨BF16 tie时输出不保证逐位一致。旧路径state验收1e-5；定制state验收2e-6、BF16 output验收2e-3。原始逐项误差全部保留，不能声称BF16 output normalized RMS达到1e-5。inactive -1策略为输出零且不修改state；实际serving只用active slots。该策略与旧CPU reference一致，不能泛称为当前GPU KDA -1分支的完整忠实迁移。

## 冷缓存消融

冷回放使用固定种子的合成非零state与BF16投影，并非捕获的真实layer输入；真实数据通过下节serving验证。三个独立进程，每个B、每个对照9组A/C/A。每个样本均单独刷冷state/history/投影和定制packed常量。Legacy自身的原始小常量及内部weight缓存没有全量显式clflush，因此Legacy比值仅作历史工程诊断，不能作为严格相同常量冷条件的设计对照。每组两个baseline平均除candidate，先取进程内比值中位数，再对三个进程比值取几何平均。绝对时间独立取中位数。以下全是完整KDA decode算子边界，含CPU dispatch；没有把它替代为七指标里的recurrence core。

"""
for policy in ("PASSIVE","ACTIVE"):
 rows=[r for r in d["cold"] if r["wait_policy"]==policy]
 if not rows:continue
 text+=f"### {policy}等待策略\n\n|B|对照|基线ms|候选ms|配对×|进程范围|最大A/A|通过5%门槛|\n|---:|---|---:|---:|---:|---|---:|---|\n"
 for r in rows:
  text+=f"|{r['B']}|{r['baseline']}→{r['candidate']}|{r['baseline_ms']:.6f}|{r['candidate_ms']:.6f}|{r['speedup']:.6f}|{r['process_min']:.4f}–{r['process_max']:.4f}|{r['aa_max']:.1%}|{'是' if r['aa_pass'] else '否'}|\n"
 text+="\n"
text+="""严格门槛按最大A/A判断，未通过的数字用于诊断，不能称为通过验收的正式加速。微内核与融合的净效果应直接看各自对照，不把不同对照的GM相乘重造总收益。

## 真实A3B serving

冻结128输入token、32输出token，B1/4/8/16，选定decoder layer1。每个cohort全部prefill先执行，随后31次纯DECODE，每次实际tokens=batch=B；没有mixed，也不通过请求数推定实际batch。所有arm共享S3 prefill。为避免当前baseline准入将B16拆成B8/B8，所有arm统一设置max-running-requests=32、max-mamba-cache-size=32，测量cohort最多16请求；这个容量控制不计作kernel设计收益。偶数batch使用E2E中间两条请求的相同排名计算TTFT/decode/E2E，原始cohort三项可加。

"""
s=d["serving"]
if s:
 text+="主候选为FuseRow1：保留更新后state的readout顺序及两处BF16边界；algebra/unroll2没有足够净收益支持默认启用。\n\n"
 text+="|B|完整算子配对×|decode整层配对×|E2E总配对×|算子最大A/A|\n|---:|---:|---:|---:|---:|\n"
 op_rows=[]
 for B in (1,4,8,16):
  pick=lambda metric:next(r for r in s if r["B"]==B and r["metric"]==metric)
  op=pick("decode_operator_ms");layer=pick("decode_layer_ms");total=pick("e2e_total_ms")
  op_rows.append(op)
  text+=f"|{B}|{op['speedup']:.4f}|{layer['speedup']:.4f}|{total['speedup']:.4f}|{op['aa_max']:.1%}|\n"
 text+=f"\n四个batch的算子配对比值几何平均为{gm([r['speedup'] for r in op_rows]):.4f}×。这只是等权汇总，不代表任何特定线上batch分布。算子A/A均超过5%，所以当前不能宣称达到正式性能验收。E2E总体变化约0–1%，没有足够证据证明稳定的总请求收益。\n\n"
 text+="优化后的完整算子只占选定decode层约7%–10%；算子提速约1.3–1.4×折算成层收益约几个百分点，符合实际整层约1%–3%的变化。MoE与投影等剩余工作使E2E收益进一步稀释。冷缓存D2的微弱增益也不能由L1 scratch省流量直接推导为DRAM加速；standalone双行微内核反汇编没有live-state的ZMM栈spill，收益小的原因不能归为实现没有寄存器驻留。\n\n"
if not s:text+="当前主serving矩阵尚未完成，不从独立算子或pilot填充七指标。\n"
else:
 metrics=[("prefill_kernel_ms","prefill-kernel"),("prefill_layer_ms","prefill-KDA-layer"),("e2e_prefill_ms","e2e-prefill"),
  ("decode_kernel_ms","decode-kernel"),("decode_layer_ms","decode-KDA-layer"),("e2e_decode_ms","e2e-decode"),("e2e_total_ms","e2e-total"),
  ("decode_operator_ms","完整decode算子（补充）")]
 text+="|B|指标|基线ms|候选ms|配对×|进程范围|最大A/A|进程数|\n|---:|---|---:|---:|---:|---|---:|---:|\n"
 for B in (1,4,8,16):
  for metric,label in metrics:
   row=next((r for r in s if r["B"]==B and r["metric"]==metric),None)
   if row is None:text+=f"|{B}|{label}|N/A|N/A|N/A|—|—|—|\n";continue
   text+=f"|{B}|{label}|{row['baseline_ms']:.6f}|{row['candidate_ms']:.6f}|{row['speedup']:.6f}|{row['process_min']:.4f}–{row['process_max']:.4f}|{row['aa_max']:.1%}|{row['processes']}|\n"
 text+="\ndecode-kernel写N/A：候选的recurrence在同一head任务内与prepare/norm融合，没有独立、可与旧边界同口径相减的墙钟。observer-only stage/profile不替代正式recurrence指标。detail行与主收益数据分开。\n"
 paths=list((DEST/"serving").glob("*/status.json"));statuses=[json.loads(p.read_text()) for p in paths]
 good=[x for x in statuses if x.get("complete") and not x.get("pilot")]
 text+=f"\n已完成{len(good)}次主模型加载，主cohort数{sum(len(x['rows']) for x in good)}；逐请求ID、真实执行几何、workspace counters、layer trace与server log均保存。\n"
 text+=f"输出token ID parity：{[x.get('parity') for x in good]}。\n"
if s:
 text+="\n### 独立detail诊断（不并入主计时）\n\n"
 text+="下面按layer_trace中的detail=true累计31步，再取三个模型加载的中位数。融合候选的conv/prepare/recurrence/norm阶段不再单独赋墙钟；其原生四项计时仅返回完整fused时间，不能用零阶段值推断零开销。\n\n"
 text+="|B|路径|完整算子ms|input projection ms|output projection ms|MoE ms|完整layer ms|\n|---:|---|---:|---:|---:|---:|---:|\n"
 for B in (1,4,8,16):
  for variant in ("Base","FuseRow1"):
   measures=[]
   for path in sorted((DEST/"serving").glob("main_*/layer_trace.jsonl")):
    calls=[json.loads(line) for line in path.read_text().splitlines() if line.strip()]
    dec=[r for r in calls if r.get("detail") and r["mode"]=="DECODE" and r["variant"]==variant and r["case"]==f"B{B}"]
    if not dec:continue
    assert len(dec)==31
    measures.append([sum(r["operator_wall_ms"] for r in dec),
     sum(r["attention_ns"]["input_projection"] for r in dec)/1e6,
     sum(r["attention_ns"]["output_projection"] for r in dec)/1e6,
     sum(r["layer_ns"]["moe"] for r in dec)/1e6,
     sum(r["layer_ms"] for r in dec)])
   if measures:
    values=[statistics.median(m[i] for m in measures) for i in range(5)]
    text+=f"|{B}|{variant}|"+ "|".join(f"{v:.6f}" for v in values)+"|\n"
 text+="\nBase的observer阶段耗时及逐层attention/MoE明细见原始layer_trace.jsonl；完整phase trace与cold profiles均为诊断，不替代主serving配对结果。\n"
text+="""\n## 复现与保存

代码：build.py、decode.cpp、validate.py、benchmark.py、common.py、decode_route.py、prepare_runtime.py、runtime_study.py、plugin/sitecustomize.py、run_serving.py、analyze.py、implementation_audit.py。host脚本负责pipeline lock和暂停/恢复amx-explore。构建和程序仅在Docker执行。

1. Docker内python build.py；python prepare_runtime.py；python validate.py --seed 31（及32/33）；host执行run_legacy_validation_host.sh补齐连续旧路径对照。
2. host执行run_cold_host.sh / run_active_host.sh。两种策略分别出表。
3. host执行run_serving_host.sh --seed 0 --pilot；按已验证候选执行seed0/1/2主serving。
4. Docker内python analyze.py；python write_report.py。

复现需要原AMX服务器Docker、模型revision和已验证native/prefill依赖。所有source/binary SHA保存在receipt和status；本目录不是能在Mac独立执行的模型实现。直接使用OP.forward时，返回output别名caller传入的buffer；调用方必须在下一次覆盖buffer前消费/复制结果。

本轮未测NUMA跨node放置，也未读取PMU DRAM流量；不得把逻辑带宽表述成实测DRAM带宽。保留旧代码作为历史对照，当前修复与候选通过显式研究路由启用。
"""
(DEST/"REPORT_CN.md").write_text(text)
print("REPORT_WRITTEN",DEST/"REPORT_CN.md",flush=True)
