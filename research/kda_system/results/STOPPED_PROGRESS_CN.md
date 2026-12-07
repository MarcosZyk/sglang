# 实验停止后的探索进度

已按用户要求停止所有实验和后续队列。绑核恢复 complete=true、errors=[]、affinity_mismatches=[]；MSR helper正常结束；隔离控制容器已退出/删除，实验容器只剩docker-init与sleep。
截至代码提交 fcbe15601e。停止之后只汇总与归档已有记录，没有运行新的benchmark。三block已取消后续安排；未重新授权前不自动继续实验。

## 已完成：P64六长度 S3/Shared 正式裁决

三加载共1350个主请求，198个数值记录。token/数值/几何/workspace/pool/隔离恢复验收通过，所有单元max A/A<=4.258%。收益均来自同进程直接配对，绝对毫秒不用于相除替代配对收益。

| L | S3 kernel ms | Shared kernel ms | 直接S3→Shared × |
|---|---:|---:|---:|
| 1024 | 1.5131 | 1.5043 | 1.0069 |
| 2048 | 2.4823 | 2.6317 | 0.9468 |
| 4096 | 5.0764 | 5.6374 | 0.9048 |
| 8192 | 8.5147 | 8.1932 | 1.0454 |
| 16384 | 16.2080 | 13.6905 | 1.1940 |
| 32768 | 34.2650 | 27.0701 | 1.2698 |

Shared在16K/32K领先，2K/4K的kernel退化，因此现有数据不支持将其视为全长度全面领先的统一方案。建议P64统一主线暂留S3。
16K/32K的Layer直接收益分别1.0432×/1.0386×，Model为1.0258×/1.0167×；kernel收益传到完整模型后很小。
正式报告见[六长度裁决](adjudication_v3/REPORT_CN.md)。

## 已完成两次加载：8K/16K/32K五条直接边

两次完整加载各55组/495个主请求，均通过33项冻结数值和21项balanced数值检查。下表只用两个完整加载的加载内中位数再取GM；完整原始数据均保留。
第三次加载在26/55组时被用户停止：237个主请求，包括26完整配对及3个未配对请求；它作为整体从下表排除，没有挑选慢/快样本，也没有冒充三加载完成。publication_accepted=false是原三加载协议的未完成标记。

| L | G→S2 × | G→S3 × | W1→W8(S1→S2) × | Value split(S2→S3) × | S3→Shared × |
|---|---:|---:|---:|---:|---:|
| 8192 | 2.3290 | 2.7987 | 1.0386 | 1.1979 | 1.0705 |
| 16384 | 2.3734 | 2.9616 | 0.9523 | 1.2728 | 1.1871 |
| 32768 | 2.1838 | 2.8258 | 0.9356 | 1.2511 | 1.2359 |

32K回落已在两个完整加载中重复出现：G→S3从16K 2.9616×降到32K 2.8258×。绝对摊销诊断中，G的µs/token变化+0.39%，S3变化+6.38%，主要是候选变慢，而非基线明显摊薄变快。
W8在8K只有约4% kernel收益，在16K/32K弱于W1。Value split仍有约20%–27%的kernel收益。不能把G→S2累计收益都归为窗口化机制，也不能把相邻消融边相乘来替代直接G→S3。
Shared的长输入收益与消除重复preparation相符，但同时改变计算、读取、共享和同步，不能据此声称已证实DDR饱和或确定了各项贡献。
完整八类计时和A/A表见[两个完整加载汇总](prefill_trend_v2/raw/completed_loads_summary.csv)。

## 已修复和核实的实现问题

- S1/S2的实际head owner排序从22/10/0修到11/11/10；独立graph六长度新旧输出/conv state/recurrent state逐位验证通过。历史实现和结果保留。
- 旧客户端失去隔离后仍可继续采样，已加200ms持续guard及专属server组终止；故障注入约201ms停止。prefill_trend_v1整轮隔离失败只归档为诊断，未混入本轮有效结果。
- Shared policy4在P64下每head两个成员，各prepare四个chunk，各consume八个chunk的64-row value分片；准备和消费都用64个计算worker，不是32-worker全局准备再64-worker全局消费。
- 原T8 scope0本来就有per-team屏障、双槽和head结束同步，不能称naive global-barrier。
- W8仍逐chunk执行state pack/decay/update，没有把源state访问次数减少8倍，也没有形成八chunk合并GEMM。
- S3/T8有31/32个team成员在同一CPU/40组，Shared则32/32跨组。该布局差异是归因边界；CPU/40组不是OS NUMA，也未测缓存跳转时延。
- 32K每层一份preparation逻辑输入为Q256MiB+K256MiB+activated FP32 gate512MiB+beta4MiB=1028MiB。它不是实测DDR流量。
- 当前没有可归因于测试顺序的实测证据；三block尚未启动，取消它不会丢失已测结果。

## 尚未完成

- preparation/consume分段重放、PMU与频率归因：尚未运行；当前不能定量拆出缓存、带宽、频率和同步成本。
- Decode B1/B4的32/48/64/80核扫描：尚未开始，没有本轮新decode扩展结论。
- 按任务数裁剪OpenMP团队、对应runtime控制和当前S3/T8直接serving复核：未构建/验证性能，不宣称有优化收益。
- EXP-1完整V7 layer/core细分、完整六长度G→Final/全部消融、自然长文、五batch decode/冷缓存和prefill四预算曲线均未完成。
本轮工作已停止。后续执行遵循用户的一轮扫描要求，不默认追加重复block或未被实证支持的防御性测试。
