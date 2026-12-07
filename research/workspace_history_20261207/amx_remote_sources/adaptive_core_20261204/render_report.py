"""Render the paired exploration results and limits."""
from pathlib import Path
import json
assert Path("/.dockerenv").exists()
from common import ROOT,HERE
DEST=ROOT/"reports/kda_system/adaptive_core_20261204"
s=json.loads((DEST/"summary.json").read_text());assert s["complete"]
c=s["confirm"];g=s["graph"];screen=s["screen"]
labels={"uniform1":"单 head 单核 / RV128","balanced":"预算分片 + 私有 preparation","queue32":"共享 preparation + RV32 队列","team_shared":"预算分片 + 固定 worker 共享 preparation"}
lines=["# 按 CPU 核数分配 KDA 工作的隔离探索","",
"固定 B1/T16384/H32/D128、C32/W8。同核数对照为冻结 S3（pv2/private W8），基准提交28aab5b196。全部代码运行、编译、测试和统计在AMX Docker。独立分支 research/amx-kda-adaptive-core-20261204 未合并到已发表路线。","",
"观察到收益，但需要同时调整value粒度和preparation分担。32核选择每head单worker；48/64/80核选择按实际核数预算分配1/2/3成员的小团队，共享窗口准备，并固定各成员的value state。","",
"## 独立确认：recurrence kernel","",
"| 核数 | 策略 | S3 ms | 新策略 ms | 配对加速比 | 三进程范围 | 消费 worker 原→新 | 最大 A/A | A/A通过 pairs |",
"|---:|---|---:|---:|---:|---:|---:|---:|---:|"]
for r in c:
 n=r["cores"];old=64 if n==80 else n
 lines.append(f'| {n} | {labels[r["variant"]]} | {r["baseline_ms"]:.2f} | {r["candidate_ms"]:.2f} | {r["speedup"]:.3f}× | {r["process_min"]:.3f}–{r["process_max"]:.3f}× | {old}→{r["consume_workers_min"]} | {r["aa_max"]*100:.1f}% | {r["aa_passing_pairs"]}/{r["pairs"]} |')
lines += ["",
"每核数3个独立进程，每进程5组A/C/A，每臂5次，取臂内中位数。A是原S3，C是候选，基准为前后A的算术均值。加速比先取每进程5个配对比值中位数，再取3进程几何均值。时延列是进程中位时延的中位数，直接相除不必等于配对加速比。状态恢复在计时外，所有样本保留。","",
"四个kernel cell均未达到最大A/A≤5%的严格门槛；这是共享机器上的探索数据，不能直接替换论文稳定性能表。80核进程间波动尤其明显。筛选与独立确认分开，不能使用筛选最好值冒充确认收益。","",
"## 完整 KDA prefill 算子重放","",
"包含short convolution、gate/beta、recurrence、gated normalization，是投影之后的KDA算子，不是整个layer/model。本轮没有重跑layer/model serving。","",
"| 核数 | 原算子 ms | 新算子 ms | 配对加速比 | 三进程范围 | 最大 A/A | 严格门槛 |",
"|---:|---:|---:|---:|---:|---:|---|"]
for r in g:
 lines.append(f'| {r["cores"]} | {r["baseline_ms"]:.2f} | {r["candidate_ms"]:.2f} | {r["speedup"]:.3f}× | {r["process_min"]:.3f}–{r["process_max"]:.3f}× | {r["aa_max"]*100:.1f}% | {"通过" if r["aa_pass"] else "未通过"} |')
lines += ["",
"额外独立种子30/31/32，每进程3组A/C/A，每臂3次。所有5个graph core入口在非零初始state下，与原graph的完整输出、conv state、KDA state逐位一致。普通调用和阶段profiling分开。","",
"## 候选及负结果","",
"| 筛选候选 | 32核 | 48核 | 64核 | 80核 |","|---|---:|---:|---:|---:|"]
for name in ("uniform1","balanced","queue32","team_shared"):
 rs={r["cores"]:r for r in screen if r["variant"]==name}
 lines.append("| "+labels[name]+" | "+" | ".join(f'{rs[n]["speedup"]:.3f}×' for n in (32,48,64,80))+" |")
lines += ["",
"上表是筛选三进程的配对统计，不是最终确认值。先筛选四候选，冻结选择，再以种子20/21/22独立确认。","",
"预算分片读取实际P=at::get_num_threads()和live head数，每head分配1～4条时间链，16行对齐。B1/H32：32核全RV128；48核为16个单成员head和16个双成员head；64核全双成员/RV64；80核为16个双成员head和16个三成员head（48/48/32行）。所有策略每head总value行数仍为128，chunk按时间递推。","",
"只做预算分片、每成员私有准备时，80个worker都有消费，但prep次数从32768增至40960，双成员head仍可能形成尾部，RV48/32没有保证更高消费效率；80核筛选整体约1.00×。参与核数增加本身没有改善latency。","",
"固定worker共享preparation：每head两槽W8，成员按chunk轮流准备，一个团队barrier发布窗口，然后各成员消费全部chunks，但只更新自己固定value行。下一窗口准备与较慢成员的上一个窗口消费可部分重叠；两槽避免覆盖正在消费的结果。不同head独立推进，没有全局窗口barrier或全序列准备，state不随队列迁核。","",
"| 核数 | S3 prep chunks | 新 prep chunks | S3 consume chunks | 新 consume chunks |",
"|---:|---:|---:|---:|---:|"]
for r in c:
 lines.append(f'| {r["cores"]} | 32768 | {r["prepare_chunks"][0]} | 32768 | {r["consume_chunks"][0]} |')
lines += ["",
"consume chunks是分片调用次数，不是等宽浮点量：RV128/64/48/32不同，但总value行数相同。48核减少S3的whole-head尾部；64核节省重复准备；80核同时分担准备和value计算，让原来的16个无消费任务worker参与。收益包含preparation去重和并行，不能全部归因于AMX多核扩展。","",
"RV32任务队列也让80个worker都有消费，但64/80核筛选约0.78×/0.93×。三段BRGEMM调用数加倍，总value浮点量未变；窗口任务可能迁移state，并产生大量扫描。80核profile扫描失败比例约98%～99%，这是次数比例，不是CPU空转时间比例。消费累计壁钟显著增加，支持消费效率下降的判断。没有PMU，不能定量拆分窄BRGEMM、缓存迁移和原子开销。","",
"## 阶段开销证据","",
"下面是独立确认profiling的worker阶段壁钟之和（ms），包含cache stall和插桩开销，不能相加作为kernel latency。旧profile按chunk计时，新profile按window计时。","",
"| 核数 | prep 原→新 | consume 原→新 | 新团队等待之和 |","|---:|---:|---:|---:|"]
for r in c:
 wait="—" if r["team_wait_worker_wall_sum_ms"] is None else f'{r["team_wait_worker_wall_sum_ms"]:.1f}'
 lines.append(f'| {r["cores"]} | {r["baseline_prepare_worker_wall_sum_ms"]:.1f}→{r["prepare_worker_wall_sum_ms"]:.1f} | {r["baseline_consume_worker_wall_sum_ms"]:.1f}→{r["consume_worker_wall_sum_ms"]:.1f} | {wait} |')
lines += ["",
"80核consume累计工作时间没有明显下降；主要收益来自准备工作分担和缩短关键路径，团队等待比64核更多。实际绑定和消费计数证明参与核数，没有证明AMX峰值饱和率。","",
"## 验证和隔离","",
"- 测试0/1/16/17/31/32/33/64/127/257/1024长度、非零state、ragged、无效slot、重复slot拒绝、W1/4/8/16及实捕获16K。输出和完整state逐位一致。",
"- 预热后native scratch增长为0，测量期间activation pool miss为0；profile与普通latency分开。这不意味着所有Torch元数据对象完全没有malloc。",
"- 32/48/64/80均是不同物理核，每worker固定单CPU place，只有一个OpenMP runtime。",
"- 原S3、原graph及原native manifest库SHA保持一致。新namespace kda_adaptive、kda_budget_team、kda_budget_graph 的build缓存和报告目录独立。",
"- 主研究分支保留28aab5b196及原dirty文件，没有修改默认serving路由。",
"",
"## 证据和入口","",
"summary.json、confirm.csv、graph.csv、screen.csv和各进程JSON保存全部普通样本、profile行、CPU绑定和SHA。verification.json为最终完整性核查，evidence_manifest.json校验证据和源码。启动错误及恢复见EXECUTION_NOTES_CN.md。","",
"torch.ops.kda_adaptive.forward(...,policy,8,False)：policy1单worker、policy2预算私有准备、policy3 RV32队列。torch.ops.kda_budget_team.forward(...,4,8,False)：共享小团队。P由实际Torch/OpenMP核数读取，不硬编码64。graph入口torch.ops.kda_budget_graph.forward(...,variant,False)，variant1/2/3/4对应候选，0为冻结S3控制。","",
"graph为显式选择的研究入口；本轮16K选型没有推广为其他长度的自动路由。复现应另开报告日期或目录，保留本次已提交原始数据。",""]
(DEST/"REPORT_CN.md").write_text("\n".join(lines))
print("ADAPTIVE_REPORT_COMPLETE",flush=True)
