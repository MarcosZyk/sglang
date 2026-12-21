# Prefill 代码阶段与消融实施方案

2026-12-21。基于 GitHub 新增讨论稿的提交 `48112350bd`；本次为源码和已有二进制审查，未运行性能实验、未修改生产 kernel。讨论稿见 [PREFILL_DESIGN_BREAKDOWN_CN.md](PREFILL_DESIGN_BREAKDOWN_CN.md)。

## 1. 拆解选择

按用户最新约定，主消融呈现三次设计增量、四个实现节点：GPU flow → naive head 内执行 → architecture-aware 单核执行 → head 内多核并行。第二步将寄存器组织、operand producer、GEMM 组织及 C/W 调优组成完整的单核优化包；主表不为每项设计或 C/W 单独增加一跳。

现有 G/S64/S1/S2/S3 继续保持原标签。Naive 必须新增合格对照，不能把已有优化微内核的 S64 当作 naive；执行器统一后的新节点也不能直接继承旧性能时钟。

| 主对照节点 | 数据流 | C | W | pv | 核内策略 | 对应直接增量 |
|---|---|---:|---:|---:|---|---|
| G | 当前 GPU-flow V7 | 64 | 全调用中间量 | GPU 原任务划分 | 当前基线 | 起点 |
| N64 / Naive | head-owned、chunk-serial direct residual solve | 64 | 1 | 1 | 合格通用实现 | G→N64：§4.1 数据流改造 |
| A32 / Arch-aware | 同 N64 | 32 | W* | 1 | 完整单核优化包 | N64→A32：§4.2 微架构协同 |
| V32 / Multi-core | 同 A32 | 同 A32 | 同 A32 | 2 | 延续 A32 的策略，适配 value 分片宽度 | A32→V32：§4.3 head 内多核 |

第二步的完整优化包包括：

1. 联合 KK/QK 系数扫描与活跃行寄存器前代求解。
2. AVX-512 producer 与 BF16/AMX operand 布局协同，减少中间 materialization 和独立转换/打包。
3. 两次 incoming GEMM 合并，形成三个 BRGEMM 的消费循环。
4. C64→C32 的计算粒度与缓存工作集调整。
5. W1→W8 等有界 preparation/consume 排序调优；W 是单核微架构配置的一部分。

以当前 C32/W8/pv1（S2 的几何）作为 A32 的初始候选，W* 表示最终明确记录的配置；当前 S3 的 C32/W8/pv2 对应 V32 的初始候选。W8 单项弱收益或负收益不自动否定完整优化包；主结论测 N64→A32 的整体净增量。优化包的累积收益是否较高必须直接测量，不能把单点比值相乘或将所有点写成已证实的正贡献。若整体配置调整为 W1，A32 与 V32 一起采用 W1。

第三步只改变 value 分片及其任务分配，保持 C/W、数学/精度、微内核策略、公共工程条件和 P-worker 入口一致；RV128→RV64 引起的必要循环/形状特化属于多核分片的实现。若多核之后重新调 W 或 producer 策略，该变化需单独标明，不能混入纯 A32→V32 多核收益。

主表需要 G→N64、N64→A32、A32→V32 三条直接边，以及 G→V32 的直接总收益。单项关闭、C/W 扫描和 Shared 对照是辅助分析，不是主消融的必备前置矩阵；只为具体已发生现象或明确论文证据缺口执行。

G→N64 是整个算法/表示/dataflow 包的收益，包含直接残差三角求解替代 GPU 变换及必要的 BF16 边界变化；它不能单独量化 inverse、recompute、snapshot 三项各自耗时。宏观取消的工作从源码和逻辑字节解释，避免人为给消除的阶段补回 dummy 工作。

## 2. 实际计算阶段：函数边界与依赖

“实现版本的递增阶段”和“一个 chunk 内的计算阶段”是两套不同概念。后者按数据依赖拆成以下内联模块；不会为每个模块新增 torch.ops、OpenMP region 或生产计时 Tensor。

| 模块 | 输入→输出 | 现行实现位置 | 拆解原则 |
|---|---|---|---|
| 输入准备 | Q/K/g→归一化 FV32 q/k/alpha | private.cpp 的 norm_row_vecnorm、prepare | 各 serial 节点共用相同公式/舍入和实现，不把公共质量变化藏入 ablation |
| 系数构造 | q/k/alpha/beta→a、coeff | cache_helpers.inc 的 kc_coeff_regs | 可替换联合寄存器版本；a 为 FV32，coeff 在规定边界转 BF16 |
| 输入/尾键 producer | q/k/alpha→rb、wb、tail | kc_incoming_bf16、paired_weight | 不依赖 incoming state，可提前准备 W 个 chunk |
| 入态预测 | S→state_b；rb×state_b→X/Y | pack_state_rows、consume 第一个 BRGEMM | 合并/拆开 GEMM 与 state packing 是独立开关 |
| 直接三角求解 | a、X、V、beta→FV32 delta | kc_solve_128、solve64/32 | 同 chunk 行间有依赖；value 列独立 |
| 局部读出 | coeff、delta_b、Y→输出 | pack_b、consume 第二个 BRGEMM | 保留 BF16 边界及 add=true 语义 |
| 状态推进 | delta_t、wb、tail、S→新 S | blocked_delta、decay、第三个 BRGEMM | 下一 chunk 的入态预测必须等此模块结束 |

prepare 已有前三项，consume 已有后四项。W 只改变这些模块的交错；readout 与 state update 合在同一 head 的消费中，移除 GPU 独立 output 所需的 h snapshots。

数学核心可写为：

```text
[X;Y] = BF16([Kbar;Qbar]) * BF16(S^T)
delta_i = beta_i * (V_i - X_i) - sum_{j<i} a_ij * delta_j
O = Y + BF16(coeff) * BF16(delta)
S_next = S * tail + BF16(delta^T) * BF16(W)
```

其中 delta solve 的 FMA/归约顺序、padding 和实际 m 均属于数值契约；不能因某个“朴素”路径改用另一套数学或精度而宣称硬件收益。

## 3. N64：合格通用参考的具体约束

N64 保留 native 的直接残差求解和即时 output/state update，不构造完整逆、U/Z 或跨 chunk snapshots。它使用四次 BF16 CPUBlas BRGEMM：Kbar×S^T、Qbar×S^T、局部读出、state update。

所有 serial 节点共同保留：持久 caller/worker scratch、完整预热、相同状态布局、相同输出初始化策略、相同 FTZ、公共 norm/gate/conv/MoE/pool、相同 P-worker 入口和绑定。通用参考同样使用优化库和正常编译器向量化，不用 scalar-only、关闭优化、volatile 或人为 barrier 构造慢基线。

N64 的微内核替代：

- 系数：两个规范的 KK/QK 扫描；与 native 保持同一 j/d 顺序、乘积和归约边界。两个扫描包含重复 decay 计算，这是所比较的真实设计成本。
- solve：普通 i→j→value 的行更新循环，以正常 SIMD/FMA 实现；不强制写内存，也不阻止编译器保留临时结果。
- producer：数学结果写入持久 FV32 scratch，再在规定位置转 BF16；B operand 使用 CPUBlas 的正常 pack。转置采用正常分块实现，不能插入嵌套线程组。
- state_b：每 chunk 只 pack 一次，供两次 incoming GEMM 共用。不能为“4→3”对照故意 pack 两次。
- readout/state update：通用库也可直接 add=true；这是合格参考的公共能力，不强加额外加法 pass 再把省掉它列为独享贡献。

阶段性 scratch 的扩容均在计时前完成。通用参考确实需要的中间缓冲和 pass 保留，但不能额外复制与数学/布局无关的数据。

## 4. 可选诊断开关：不拆分主表的第二次增量

仅在存在明确解释需求时，在 A32 的固定 C32/W*/pv1 配置上替换一项，其它函数和 executor 保持相同。这些开关用于定位组合收益或问题，不要求每项显著，也不要求在主消融前全部测完；其比值是在其它优化已存在时的净贡献，不能相加为优化包收益。

| 开关 | native | 唯一替代 | 可以回答什么 |
|---|---|---|---|
| coeff | 当前 kc_coeff_regs | 同精度的分离 KK/QK 扫描 | 联合扫描和寄存器组织的组合收益；不能单独归为 24-ZMM |
| solve | 当前活跃行驻留版本 | 正常编译的行更新参考 | 特化前代循环的净收益；若编译器生成等价循环，如实报告 |
| producer | 直接 BF16/packed producer | 持久 FV32 materialize→转换→通用 pack/transpose | 消除中间 pass 的模块组收益 |
| incoming | 1 次 2m×RV×D BRGEMM | 2 次 m×RV×D BRGEMM | 4→3 调用组织的净收益；state_b 始终只 pack 一次 |

producer 包含 rb、wb、state_b、delta_b、delta_t 的生成；若它显示明显收益，再按实际疑问只拆 state pack 与其余 producer，初始不做五路 producer 全矩阵。coeff 的联合计算和寄存器驻留也是耦合模块，不先造不合理的“只保留 24 个寄存器”对照。

incoming 的拆开路径仍读取同一 rb 两个子区、写同一 inter 上下区；其余两次 GEMM及 add=true 不变，避免与 producer 一次性混改。

三个 BRGEMM 的实参均经公共包装传递；normal run 不启用 shape/phase 日志。JIT 后端核验是另行的未计时功能检查，不能拿静态 .so 中没有 tdpbf16ps 判定 CPUBlas 不走 AMX。

## 5. 代码组织与调度公平性

实施时抽取一份 `native/prefill_core.inc`（建议名称）：共享数学、布局和 scratch，以 C、RV 及四项实现策略为模板参数。保留现有 public operator ABI。

- `prepare<C,Producer,Coeff>`、`consume<C,RV,Producer,Solve,Incoming>` 为内联模块。
- variant→模板实例的选择发生在 C++ 入口、parallel region 外；不在内层 j 循环动态分派，不以多次 Python/C10 调用实现 ablation。
- 当前 private/shared wrapper 调同一数学 core；新的 `native/prefill_ablation.cpp` 只负责 opt-in variant 注册，不保存第二份生产实现。
- 正式替代函数以清晰枚举描述四项策略；不复活旧 mode/tune 的大量历史组合。
- 每个 (C,RV) 单独持久 scratch，W 按容量增长。C32 与 C64 不共用错误 leading dimension；不能为每次切换新建/销毁 scratch。
- runner 导出实际 C/W/pv/四项策略、活跃任务数、CPU 映射及 workspace capacity；不会仅按一个“variant 名”推定实际执行配置。

三条主增量共用的 executor 必须先统一：

1. P64 仍按当前 cpu_plan 的后两物理组各 32 核，预留全部 SMT 兄弟。
2. N64/A32 的 32 个 owner 在两组各 16 个；不能让 C64 的前 32 owner 被 domain 排序全部挤到一组。
3. pv2 的同 head 两个 worker 尽量位于同一物理组，每组 16 个 head；两成员独立持有相邻 value/state 行。
4. P-worker 创建与入口、正常 region 结束同步均保留；pv1 的 32 个空闲 worker 与 pv2 的 64 个活跃 worker 如实报告。不要单独为 pv1 裁团队再称为纯 value 切分。
5. private consume 内没有 chunk/window/head-local 数据依赖屏障，仍有入口与结束的 OpenMP 同步。“Sync-free”只描述 value 分片之间无需细粒度同步。
6. Shared 改变 producer 去重、共享 footprint、同步及潜在 CPU placement，只能作组合设计的对照；其总差值不是纯 preparation 或纯 barrier 成本。

当前 private.cpp 和 c64.cpp 都存在 CPU/domain 排序；S1/S2 经 shared.cpp policy1 的 task=tid 静态分配绕开该排序。N64→A32 主对照和可选 C 对照都不能直接混用这两种 executor。

## 6. 讨论稿中需修正的硬件表述

### 已核实的寄存器事实

Docker 内只读检查 AMX 现有 `kda_head_reuse_20261202.so`。本地/AMX source SHA 相同：

- private.cpp：`15cac009213a276796461ef5085bc4598e6c97c9b7a2d19b554776dd58aeec20`
- cache_helpers.inc：`08d524cf6198eb61febb3fd34bb124eb51a655f5f8682b06b12023b400cf59b7`
- .so：`ed9b12266187f9466c07ee056b73717ccc03f3d4834cd50f2736db21cb34784d`

kc_coeff_regs 范围 0x18300–0x186dc：存在两份 64B 向量落栈，不是函数参数或仅 scalar prologue。

```text
183b4: vmovaps %zmm6, 0x8(%rsp)
183ef: vmovaps %zmm1, -0x38(%rsp)
1851a / 18681: vfmadd231ps 0x8(%rsp), %zmm8, %zmm0
1856f: vfmadd132ps -0x38(%rsp), %zmm8, %zmm1
```

前两条在每个外层 i 的初始化中；读取在内层 j 路径。当前可称“联合扫描、主要向量驻留寄存器”，不能称“24 个向量全部驻留、零 spill”。未量其 latency，不把发现 spill 直接等同于性能瓶颈。将来若调整寄存器组织，作为独立修改保存与验证，不能覆盖现有版本的消融。

kc_solve_128 范围 0x17ff0–0x182f9：该函数未发现向量 stack spill；活跃行保留在八个 ZMM，内层 FNMADD 使用先前 delta 的内存 operand。这只核实该函数，不外推到 inline solve64 或整个 worker。

复查命令（Docker 内）：

```sh
objdump -d -C --no-show-raw-insn --start-address=0x18300 --stop-address=0x186dc research/kda_system/build/native/kda_head_reuse_20261202/kda_head_reuse_20261202.so
objdump -d -C --no-show-raw-insn --start-address=0x17ff0 --stop-address=0x182f9 research/kda_system/build/native/kda_head_reuse_20261202/kda_head_reuse_20261202.so
```

### Operand 与缓存边界

- ZMM→TMM 通过 memory operand 交换，仍有 store/load。称“融合转换/打包，消除中间 materialization/pass”，不称无内存交换的“零拷贝”。
- rb、coeff 是普通 row-major BF16 A operands；state_b、delta_b、wb 是 VNNI B operands；delta_t 是普通 BF16 delta^T A operand。不能把所有转置输出统称 VNNI。
- 3-BRGEMM 对比 4-BRGEMM 减少一次调用和切换；两种实现均可复用一次 state packing，不能声称源 state pack 次数天然减半，也不能据此给出 AMX 物理加载量减半。
- add=true 仍由 backend 加载/存储 FV32 C；它省掉显式单独加法 pass，不表示跨函数保留 TMM accumulator。state decay 的独立扫描仍存在。
- C64/pv1 的 delta 行 stride512B 访问 64-set L1D 中的 8 个 set，每列面板分别占 8 ways；C32 为 4 ways。单靠这个模型，C64 自身也没有超过 12 ways，不能推出 C32“零冲突”。C32/pv2 的 row stride 是256B，对应16个 set。并存的数组、base alignment、stack 和 state 都影响实际冲突。
- sizeof(Prepared) 可由数组和 alignas64 核实；PrepWork/RowWork 的 sizeof 是 vector 对象大小，不是 heap payload。堆分配容量、64B 对齐、compiler stack 和 JIT scratch另行记录，不能把所有数组都称已 64B 对齐或已驻留 L1。

### 分阶段的逻辑 scratch 账本

以下为数组 payload，KiB=1024B；不含输入/输出、公共 graph workspace、对象/allocator overhead、compiler stack、JIT scratch及其它已缓存 RV 配置。不是实测 cache residency 或峰值内存。

```text
Prepared(C) = 6*C*D + 6*C*C + 4*D
PrepWork(C) = 12*C*D + 4*C*C
RowWork(C,RV) = 2*D*RV + 16*C*RV
State(RV) = 4*D*RV
private window payload = W*Prepared(C)
```

| 几何 | state | RowWork | PrepWork | window | 合计 KiB |
|---|---:|---:|---:|---:|---:|
| C64/RV128/W1 | 64 | 160 | 112 | 72.5 | 408.5 |
| C32/RV128/W1 | 64 | 96 | 52 | 30.5 | 242.5 |
| C32/RV128/W8 | 64 | 96 | 52 | 244 | 456 |
| C32/RV64/W1 | 32 | 48 | 52 | 30.5 | 162.5 |
| C32/RV64/W8 | 32 | 48 | 52 | 244 | 376.5 |

§4.2 的 single-owner 示例用 RV128；376.5 KiB 应放在 §4.3 的双 worker 示例。小于 L2 容量只支持容量可容纳，不能证明实际 residency；执行中 prep/consume 的活跃集合也不同，payload 求和不是各步 L1 工作集。

W8 预热后再切 W1，capacity 可能仍保留 W8 高水位。比较 latency 可如实保留这项共同初始化；宣称 W1 降低实际分配内存需要固定模式独立容量账本，不自动追加模型加载。

G 的“Vmat”也要定义数组范围。当前 core_prefill_prefix 不拥有 prefix，Work 数组的逻辑 payload 为 qn/kn + U/Z/Kend/delta + F/inv + diag + snap。B1/H32/D128/C64、L4096 且大 grid 下合计296 MiB；L32768 为2368 MiB。另有借用的64/512 MiB prefix、输出和公共 graph buffers，不能混算成全部被消除的 Vmat。它们不是实测 DDR 流量或峰值 resident memory；inv 的小 grid 条件及持久高水位也要保留。

## 7. 计时与验证的最小实施顺序

本节为后续实施规范，不是本次启动的实验清单。

先机械抽取共享 core，并验证现行 S3/Shared/C64 的输出和状态、ABI、leading dimension与稳态容量；再加入合格 N64 与完整 A32/V32 策略。四项 opt-in 替代函数只在需要对应诊断时实施，不作为主表的强制前置。同 C/RV 的调度/布局替代应逐位检查；C 改变或 G/native 跨算法沿用预先声明的数值阈值，不临时放宽。参考函数若因编译器生成等价代码而未产生预期差异，如实报告，不以 volatile 强造差距。

main latency 包住一次完整 recurrence C++ 调用，覆盖 prepare、consume、输出处理、正常 dispatch 和结束同步。conv、gate/beta、gated norm与投影保持当前 prefill_kernel 边界。公共 wrapper clocks 当前在 boxed core 调用前后记录；新增 C++ body 时钟若需要，使用固定 thread-local 数据并同时保留旧指标，显式标清边界，禁止把 body 与 wrapper 数值混用。主计时没有逐 chunk phase clock。

worker phase、AMX JIT opcode、spill/operand shape为单独的未计时或诊断验证，不能用各阶段独立中位数相加替代主时钟，也不能把 worker CPU sum 当 wall-time 贡献。

后续明确开展实验时，优先完成 G/N64/A32/V32 四节点的直接主对照，以完整第二步优化包为测量对象。无需先跑单点关闭或 W×pv 矩阵；只为已发生的异常或明确论文证据缺口增加辅助对照。沿用一次干净模型加载、3 A/C/A、全部样本和前后隔离恢复，不默认跑微消融×六长度×四核数，不自动补三加载/三 block。完整论文矩阵按后续明确任务安排。

## 8. 交付状态

本次已 pull 讨论稿、核对实际调用/数据依赖、对现有 .so 做 Docker 内静态反汇编，保存本方案。尚未实施新的 N64/A32/V32 主节点、模板 core 或公平 executor，未运行新的功能或性能测试；三次主增量的净收益和 tdpbf16ps JIT 逐形状核验仍待实施。现行 S3 默认与已有数据标签保持原状。
