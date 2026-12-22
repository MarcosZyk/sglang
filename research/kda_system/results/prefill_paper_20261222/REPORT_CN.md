# AMX KDA prefill：三层主结果、完整消融与核数扫描

2026-12-22。全部授权配置已完成：B=1，P64 的 1K/2K/4K/8K/16K/32K，四条直接边 G→N/N→A/A→V/G→V；B1/L16K 的 P32/48/64/80 G→V。三个层次均使用同一批真实 serving 请求，主表与消融的 G→V 完全共享，核数扫描的 P64/L16K 也直接复用。没有删除样本或追加性能重跑。

## 口径与设计节点

G 是原 GPU flow 的 **CPU/AMX 移植基线**（canonical V7），不是 GPU 实机延迟。模型为 Kimi-Linear-48B-A3B-Instruct，27 个 decoder layer、20 个 KDA 调用，H=32、D=128；QKV 为 BF16、gate/beta/state 为 FP32，1K=1024 tokens。GPU flow 使用 C64、state value tile32，output tile64。

| 节点 | 代码配置 | 相比上一步的设计 |
|---|---|---|
| G | canonical V7/C64 | 保留 GPU 的分阶段计算、chunk 并行、state snapshot 与独立 output grid |
| N | C64/W1/flags4/pv1 | 将算法改为 head 内顺序执行；标准 BRGEMM incoming 合并作为共同优化已计入 N；持久 workspace 与正常库 GEMM |
| A | C32/W8/flags3/pv1 | 寄存器与向量计算替代 reference 临时中间量、producer 端 VNNI operands、C32/W8 准备/消费窗口共同组成一次 architecture-aware 增量 |
| V | C32/W8/flags3/pv2 | 每个 head 的 value/state 分成两个不重叠 RV64 切片，private preparation，保持同一窗口；无 head-local barrier |

N→A 不再包含普通 incoming BRGEMM 合并。窗口设计控制每核工作集、改善 state/中间量局部性；不把 W8 写成所有 state 内存访问次数简单除以8。代码：[graph](../../native/graph.cpp)、[native ablation](../../native/prefill_ablation.inc)、[serving](../../runtime/serving.py)。

kernel 为 layer_idx=1 的完整 C++ run_out body：包含参数检查、共同 output zero、prepare、consume、OpenMP 派发与结束同步；排除 Python/C10、投影、conv/gate/prefix/norm。layer 为完整 KimiDecoderLayer(index1)，包含其投影、KDA 与 MLP；model 为 KimiLinearForCausalLM.forward，包含全部正常前向，排除请求调度/HTTP/trace IO。全模型 20 次 KDA CPP 之和另存为辅助指标。Prefill 使用自然 serving 缓存状态，未套用 decode 的 cold_all，也未在计时前插入额外空 parallel region。

每条直接边为3组 A/C/A、每臂一次请求，收益是 median[(A1+A2)/(2C)]。下表延迟来自“收益中位数对应的实际 pair”，所以每行的延迟比与收益严格相符；不同层次可对应不同 pair，全部 IDs 在 JSON 中。独立 node medians 只作描述性辅助，不替代直接配对。

## P64 六长度主结果

全部延迟单位 ms。

| L | kernel G→V | kernel收益 | layer G→V | layer收益 | model G→V | model收益 |
|---|---|---|---|---|---|---|
| 1K | 3.323 → 1.362 | 2.441× | 17.386 → 15.387 | 1.130× | 426.422 → 388.761 | 1.097× |
| 2K | 5.839 → 2.230 | 2.618× | 27.812 → 24.480 | 1.136× | 688.484 → 623.262 | 1.105× |
| 4K | 11.315 → 4.286 | 2.640× | 45.740 → 40.282 | 1.135× | 1188.326 → 1067.246 | 1.113× |
| 8K | 22.483 → 7.969 | 2.821× | 83.753 → 70.230 | 1.193× | 2348.477 → 2092.196 | 1.122× |
| 16K | 46.540 → 16.281 | 2.859× | 162.122 → 128.651 | 1.260× | 5075.899 → 4495.691 | 1.129× |
| 32K | 94.927 → 35.563 | 2.669× | 310.955 → 251.186 | 1.238× | 12383.148 → 11179.305 | 1.108× |

[主表 CSV](main.csv) / [JSON与sample IDs](main.json)；图：[PDF](main_latency.pdf) / [SVG](main_latency.svg)。

## 完整 G→N→A→V 消融

以下是 kernel 的四条直接边，G→V 就是主表的同一数据，不能用前三列相乘代替最后一列。

| L | G→N | N→A | A→V | G→V |
|---|---|---|---|---|
| 1K | 1.364× | 1.502× | 1.137× | 2.441× |
| 2K | 1.306× | 1.633× | 1.226× | 2.618× |
| 4K | 1.290× | 1.651× | 1.254× | 2.640× |
| 8K | 1.302× | 1.727× | 1.282× | 2.821× |
| 16K | 1.310× | 1.709× | 1.276× | 2.859× |
| 32K | 1.351× | 1.574× | 1.209× | 2.669× |

G→N 为1.29–1.36×，N→A 为1.50–1.73×，A→V 为1.14–1.28×。三项贡献在六个长度均为正。N→A 是主要增量，private pv2 是较小且稳定的进一步增量；不把其收益描述为理想2×。

[消融 CSV](ablation.csv) / [全部三层72行](ablation.json) / [kernel图 PDF](ablation_speedup.pdf)。layer/model 的三步消融也由相同请求采集，完整结果在CSV/JSON，未另外运行模型。

三个增量的乘积和直接 G→V 最大相差 **4.55%**；独立 node medians 推出的总比值和直接 G→V 最大相差 **1.23%**。这属于不同配对的描述性差异，不作跨边连乘结论。主表、消融总边、核数P64点则逐字段与 sample IDs **完全一致**，不是“接近”。

## L16K 核数扫描

| P | kernel G(ms) | kernel V(ms) | kernel收益 | layer收益 | model收益 | V的三个C臂范围(ms) |
|---|---|---|---|---|---|---|
| 32 | 89.462 | 34.420 | 2.599× | 1.231× | 1.146× | 33.481–34.911 |
| 48 | 62.038 | 36.110 | 1.718× | 1.122× | 1.094× | 33.335–36.240 |
| 64 | 46.540 | 16.281 | 2.859× | 1.260× | 1.129× | 15.533–16.494 |
| 80 | 39.161 | 17.313 | 2.262× | 1.162× | 1.101× | 16.962–17.631 |

[核数 CSV](core_scaling.csv) / [JSON与样本范围](core_scaling.json) / [图 PDF](core_scaling_latency.pdf)。图中误差条为3个实际pair的观测 min/max，不是置信区间；跨核数来自不同模型进程。

机器为 Intel Xeon 6982P-C，单 socket、120物理核/240逻辑核；OS 暴露1 NUMA node，但按用户提供的0–39/40–79/80–119三组物理属性分配。P32取最后一组32核；P48/P64在后两组各24/32核；P80再取第一组16核。使用 interleaved worker 编号，预留全部 SMT 兄弟，服务/helper/背景按 cpu_plan 分开；P 不含4个支持核。实际单核 affinity 与 worker列表、所有恢复回执均已验收，详见 [provenance](provenance.json) 和 raw archives。

### 32→48 的平台与代表层轻微反向

| P | V head teams | 活跃 value workers | 每worker最大head数 | G state阶段128个tile的最大任务轮次 |
|---|---|---|---|---|
|32|16|32|2|4|
|48|24|48|2|3|
|64|32|64|1|2|
|80|32|64|1|2|

V 的准备和消费都由同一 worker 顺序处理其 head。P48有8个team仍做两个head，不能期待按48/32线性缩短最长任务；P64才将全部team降到一个head。G 的 state grid 是32heads×4个BV32切片，其他 chunk/output grids 还包含大量独立任务，因此 G 和 V 的并行曲线不同，G→V相对收益可在48核下降。

代表层 V 的 P48/P32 为36.11/34.42ms，约4.9%差异；两个实际 C 臂范围为33.33–36.24与33.48–34.91ms，重叠，不能仅凭一个点宣称稳定反向scaling。同请求20个KDA CPP的平均值，V中位数为 **34.09ms(P48)、34.28ms(P32)**，基本相同，支持“两轮任务的平台区间”。这是辅助证据，主表仍保留代表层数据，未换指标或删掉较慢的C臂。完整 [20个KDA平均值](core_scaling_mean20.csv)。

### 64→80 的并行上限

B1/H32/pv2只有64个value任务。P80使用32个owner，将这64个计算worker留在后两物理组；额外16个worker保留公共parallel入口/结束与全模型资源。旧40-owner映射会让部分value切片进入前物理组，本次已在独立P80 build修复，功能和任务覆盖均通过。这个紧凑映射不改变数学、C/W、pv或P64路径；更大B时owner可以继续增加。

V在80核为17.31ms，相比64核16.28ms约增加6.3%，计算任务没有增加，已经进入上限区域；本轮不将这1.03ms未经分解地全部归因为barrier或频率。G仍可加速到39.16ms，model其余计算也使用80核，所以相对kernel收益回落、model绝对延迟继续下降是可解释的。不能把“预算80核”写成“V有80个活跃value worker”，也不要求这一曲线单调。

## 为什么三层收益不同、32K model收益回落

以下是P64所有正式G请求的描述性中位占比。

| L | 首个CPP kernel/代表layer | 20个KDA CPP/model | 20个完整KDA operator/model |
|---|---|---|---|
| 1K | 19.06% | 15.39% | 23.69% |
| 2K | 20.64% | 16.59% | 24.10% |
| 4K | 24.62% | 18.84% | 26.80% |
| 8K | 26.97% | 18.94% | 28.19% |
| 16K | 28.84% | 18.19% | 27.41% |
| 32K | 30.35% | 15.08% | 22.70% |

kernel只占基线model的15–19%，所以2.4–2.9× kernel加速通常转化为约1.10–1.13× model加速。完整operator与model的节省在同一个pair里核对，不能把一个代表kernel直接乘20替代实际累计值。

16K一个实际G→V pair中，model节省580.21ms，20个完整KDA operator节省577.70ms；差额只为G模型的0.049%。32K代表pair中分别为1203.84/1235.53ms，差额为-0.256%。全部18个总边pair的其他model工作差额，绝对值最大只为G模型的 **0.59%**。这支持model收益来自KDA，而非明显的非KDA阶段漂移。CPP-only的收益还要经过kernel外KDA阶段，不能保证简单Amdahl值与实测完全相等。

32K时20个CPP的model占比由16K的18.19%降到15.08%，完整operator占比由27.41%降到22.70%，因此model收益从1.129×降到1.108×正常。其余前向工作增长更快，模型存在7个full-attention layer；本轮未单独计时attention，也未把未测到的频率/带宽当作因果证据。[同pair组件节省](savings_consistency.csv)。

## 与历史P64/16K的核对及短负载边界

三行均使用收益中位数对应的实际pair，单位ms：

| 上下文 | G | V | 直接收益 |
|---|---|---|---|
| 历史冻结输入回放 | 47.018 | 16.960 | 2.772× |
| 本次原输入/原.so/原协议回放 | 46.510 | 16.263 | 2.860× |
| 本次真实serving | 46.540 | 16.281 | 2.859× |

原协议控制只做一次3组配对，0模型加载。按原summary口径，G/V延迟相比历史约-1.15%/-4.11%，收益+3.16%；当前serving与当前回放几乎一致。P64的native .so SHA256仍为27a3c65653d409b0eb2731d8d7c555c8d8d1e37e0334ad8473941ffb7329bfc0，G也保持原始SHA。核数P64点直接复用主表的l0_s220–l0_s228，没有第二次P64模型加载。[历史兼容性](historical_compatibility.json)。

历史六长度kernel表是冻结首层输入的回放：每臂显式刷新固定QKV/gate/beta/prefix并恢复state，全部在timer外；本轮是实际model上游计算后自然消费，同一个C++ timer但缓存/线程前序并不等同。因此本轮1K的2.44×不与历史3.07×拼接为一张paper主表，短负载差异也未假定由某一种派发机制定量造成；历史1K最大A/A约12.45%，本轮总边kernel最大约2%。本轮主表与本轮ablation/core口径一致，历史原始记录完整保留。[六长度历史上下文差异](historical_context_by_length.json)。

## 执行、正确性与归档

- 全部构建、功能、运行、分析、画图在Docker中完成。4次模型加载，243正式serving请求/81个pair，60个去重warmup请求；P64是216正式请求/72个pair，其余各9请求/3个pair。无三block、三加载或A/A触发重跑。
- 所有main输入B1/L正确、EXTEND一次、cached_tokens=0、20次KDA；节点正确、kernel≤operator≤layer≤model，main workspace/pool增长为0。所有节点/核数的同L16K输入token与输出token hash一致。
- 初始4-worker T513检查新graph与旧G/N/A/V的output/conv/recurrent state逐位一致；A/V逐位一致，跨算法finite且NRMS≤0.02。每核数模型退出后，在仍有效的隔离内验证实际worker/team/task/chunk覆盖与尾chunk，多window；P80明确64活跃value workers/16 inactive。P64原16K回放另核验full input和非零/部分/无效slot合同。实际model token parity与kernel tensor误差验收分别记录，没有宣称G与native全模型tensor逐位相同。
- 每组实验前后清理服务与IPC、保存隔离审计并恢复原affinity/cpuset/容器状态。全部outside_userspace_overlap=0，恢复errors=0、affinity_mismatches=0；没有因A/A删样本。本轮所有消融kernel最大A/A6.53%，主G→V kernel最大2.28%，核数scan kernel最大6.07%，均作描述性统计。
- P32/P48/P64复用原native binary；新graph/P80 compact native在独立ignored build/native/prefill_paper。旧native源码commit为028ada7ae8，当前header新增P80分配与旧binary的source明确分开，不能将新header hash冒充旧binary源码。详见 [build provenance](build_provenance.json)。
- 两个汇总问题已修复，未重采性能：单G→V回放子集的汇总不能假定N/A也有样本；prefill-only请求的e2e_decode_ms恒为0，加速比应标记undefined。完整raw与恢复回执通过后仅重新导出统计，原0值与错误恢复说明保留。
- PDF/SVG/PNG静态图由Matplotlib生成，仅使用相同导出pair；画图依赖位于ignored build/plot_deps，安装发生在性能采集结束后。[environment](environment.json) 的lscpu在容器恢复后读取，CPU列表不是本次计算mask，实际每组mask以provenance为准。

[全部pair](pairs.json)、[一致性检查](consistency.json)、[完整组件](components.json)、[原始归档SHA](raw_manifest.json)、[完成标记](complete.json)。5个raw tar.gz保存四组模型实验及16K控制的全部样本、trace、状态、隔离快照/审计、功能与恢复；没有抛弃较慢/负面样本。

## 配置与重现

配置：[P64](config_p64.json)、[P32](config_p32.json)、[P48](config_p48.json)、[P80](config_p80.json)、[历史控制](config_replay_control.json)。从AMX项目根运行 bench/run_isolated.sh，选对应config、全新out、P和预算；service/interleaved。P64预算3600秒，其余1800秒。runner内部强制Docker与scope；不要默认重跑已有完整矩阵。

离线导出器：[export_prefill_paper.py](../../bench/export_prefill_paper.py)，输入四组raw解压目录和历史控制目录。Docker中用 --no-figures 可仅依赖标准库导出全部表，默认额外需Matplotlib；对其余raw目录使用 --p32/--p48/--p64/--p80/--replay 指定。表、指标、sample IDs和范围均由同一导出器生成。功能审计：[verify_prefill_paper.py](../../bench/verify_prefill_paper.py)。
