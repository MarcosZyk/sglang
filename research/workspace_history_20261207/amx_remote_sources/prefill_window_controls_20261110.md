# Bounded-window prefill 的容量、首次触页与调度对照

日期：2026-11-10。本文为源码与实验设计审计，不包含新测量。新增 kda_flow_balanced.inc 已交给 root 编译；本审计不修改已交付的 inc。

## 1. 为什么原窗口实现可能慢

Prepared buffers 的大小为 N*H*min(W,maxChunks)*(6CD+6C²+4D) bytes。C32/D128 时每 chunk/head 31,232B。

| Batch / heads / W | Prepared 容量 |
|---|---:|
| B1 / H32 / W8 | 7.625MiB |
| B1 / H32 / W32 | 30.5MiB |
| B4 / H32 / W32 | 122MiB |
| B8 / H32 / W32 | 244MiB |

这些是实际保留表示的容量，不是 DRAM traffic 或 cache miss 测量。输入 tensor 和 output/state 不包含在表内。当前原 streaming core 的 private worker scratch 约194–298KiB，加 head state 64KiB，通常低于每核2MiB L2；新 shared prepared 的数十/数百MiB不会全部驻留每核L2。

第一版 `std::vector<T>(size)` 会在 caller 侧零初始化 payload，串行首次触页，且 producer 之后还要再次覆写有效数据。这是可直接计时定位的新增工作。换成 raw/at::empty 后，首次触页移到 producer；它仍是实际成本，不能因为进行了并行准备就忽略。大型 fresh 分配的释放/unmap 也需要单独计量。

输出从 zeros 改为 empty 则同时改变另一个大 tensor 的触页行为。为了判断 prepared 的机制，所有准备-buffer对照必须共享相同 output 初始化策略；root 的 V2 已统一恢复 zeros。

## 2. 最小四臂，统一 storage allocator

固定同一个 ServeGen 长 B1 请求、C/W/RV、核数、QKV/state、数学和 output=zeros，用同一种 ATen empty storage 实现下面四臂：

| 臂 | Prepared lifetime | 初始化 |
|---|---|---|
| A | 每 call fresh | caller 显式 zero，再 producer 计算 |
| B | 每 call fresh | producer 直接写满消费字段 |
| C | caller-TLS resident | producer 直接覆写消费字段 |
| D | caller-TLS resident | 每 call caller 显式 zero，再 producer 计算 |

A/B 不能用不同 allocator（例如 std::vector 与 at::empty），否则初始化、allocator 和 first-touch 同时变化。C/D 的 resident storage 用原始 ATen buffer 或未初始化 aligned storage；不能在 reuse 时再次调用会自动零填充的 vector resize。

B/C 对照持续 allocation/fault 的影响；C/D 在已驻留页面上定量测冗余 zero-store；A/B 与 D/C 的差别揭示冷首次触页/放置影响。A/D 保留 caller 初始化，提供另一组 fresh/resident 对照。顺序应旋转，并保留 A/A；缓存 warmup 与首次 setup分别留数据。

消费语义要求：rb 的 2m 行全部写入；coeff 的因果上三角/padding 必须零；L 的所有被读取严格下三角位置必须写入；Wend 所有 token pairs/padding 必须写入；tail 全D写入。否则 raw/resident 会将未初始化或上次 window 内容带入运算。候选不能偷偷改变 FP32 recurrent state 的精度。

## 3. 计时与 fault 边界

报告排他的边界：output allocation/init；prepared allocation/init；prep phase；state phase；release。记录 process minor/major faults、user/system CPU，避免只测 caller CPU而漏掉 workers 的 faults。

首次 resident setup 单独测；稳态只在 setup 已完成后比较。完整 core latency仍包含所选择的 lifecycle，不把缓存 setup 当免费。不同 sequence-length/output 的请求对比要同步源输入与实际 geometry。

## 4. W 并不是纯 cache-capacity 单因素

改变 W 同时改变 prepared 容量、window 数、parallel_for/barrier 次数和准备阶段任务供给。仅从 W32 比 W8 慢不能认定 cache miss。

先在 prep tasks 均足够提供所有核心任务的 W8/W32 上比较，固定 C/RV/负载，并拆开：

- 一次 setup 与 steady phase。
- 每个 window 的 dispatch/barrier 次数与耗时。
- 归一化到有效 chunk 的 prep/state 成本。
- measured faults/system CPU。

可增加一个同 allocator 的 reserve-capacity control：固定 active W8 和相同运算/调度，只将 reserved capacity 提高至 W32，并保持未用部分不触碰。若仅容量 reservation 不影响 steady phase而 fresh setup变差，证据指向分配/初始化，而非 active cache working-set。若 active W变化后 phase perchunk成本仍显著变化，再结合访问顺序、ownership或可用 cache counters分析。

不应将 reserve容量、逻辑LLC 504MiB、三个物理域的距离混成一个解释。CPU逻辑NUMA展平下，producer先触页与consumer所在核心/物理域可能不同；稳定的head/domain ownership应与cache容量分别验证。

## 5. 更小的调度候选：LPT whole-head bins

`kda_flow_balanced.inc` 保留原 complete core 的所有数学/packing，按 ceil(sequenceLength/C) 的 head权重下降排序，并将下一head放到当前最轻的 bin。P=min(core线程数,有效head数)，每个bin由一个 parallel_for task消费。

对 H32、64核、混长 `[326,624,1286,2908]`、C32，head权重为11/20/41/91。原连续 task分块可能将两颗长head放给一个worker，留下只有短head的闲worker。LPT将32颗长head分别放到32个bins，将中短heads放到剩余bins。此处是调度的可验证预测，不是性能结果。

调度工作量 O(J log J+J log P)，metadata O(J+P)，无大 prepared workspace、无额外系数生成、不改变单head chunk因果顺序。等长与B1是必要的开销/局部性退化controls，因为没有length不均衡收益。

新文件对原 kda_next task内部数学主体做了逐字符核查，11,186字符完全一致；新变化只有任务排序、bin遍历、真实order对应的 Scratch 模式预判及共享输出helper。root负责完整编译、数值和计时验证。
