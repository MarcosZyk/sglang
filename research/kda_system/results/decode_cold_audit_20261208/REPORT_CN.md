# Decode baseline、冷缓存和派发成本复核

本次完成实现审计、独立数学检查和冷缓存测量入口修正，没有加载模型或重新扫描性能矩阵。生产 native/decode.cpp 及 .so 保持不变。此前自然 serving 主表与热/冷 state 微诊断保留原始值，但它们均不能被重标为逐调用 cold_all 数据。

## 冷缓存口径已经落到执行代码

按用户 2026-12-08 的要求，每次被计时的 decode kernel 调用前，统一清其所有数据范围：当前 active slots 的 recurrent/conv state、投影与 gate 输入、packed constants、indices、caller 的 qkv/core/output workspace。预热只用于完成持久分配、packing 和 worker 初始化，不能让被计时调用沿用热 state。

[bench/decode_cache.py](../../bench/decode_cache.py) 用 cache-line 对齐的 CLFLUSHOPT 清范围，开始前 MFENCE、结束后 SFENCE；重叠范围合并，包含不对齐张量的首尾 cache line。只清 active slots，不扫描服务池中的全部 inactive state。flush 完成后直到 OP.forward 不再读取 tensor 数据。

[runtime/decode.py](../../runtime/decode.py) 提供仅 benchmark 启用的 BEFORE_KERNEL hook，放在 workspace/indices 准备后、完整 C++ forward 之前。正常 serving 未设置 hook 时保持原调用路径。每次原生调用都应用相同准备方法，Base/Native 的范围相同，未加入空 parallel region 来提前恢复 team。C++ 时钟仍只包括检查、全部计算和真实 OpenMP 派发/同步。

[bench/run_once.py](../../bench/run_once.py) 对含 decode 的配置默认并强制 decode_cache_policy=cold_all，构建小型 cache 控制库并保存来源；[runtime/serving.py](../../runtime/serving.py) 每步记录字节数、范围数、调用次数和计时区间外属性，并要求一次 DECODE model forward 的20次 KDA 调用均经过冷缓存 hook。[bench/analyze.py](../../bench/analyze.py) 的 kernel 导出验收这些记录。显式 flush 在 model/operator/layer 的外层计时之内，这些外层时钟会标注包含准备成本，不能用于正常 serving 的 layer/model 收益；本任务使用完整 C++ kernel 时钟。

[bench/diagnose_decode_workload.py](../../bench/diagnose_decode_workload.py) 是唯一的 captured-input 性能微入口，新运行仅接受 cold_all，保留正常前置 BMM，不再连续两次执行 KDA 来暖数据；支持 B1/2/4/8/16 和32/48/64/80个 worker。原 decode_cost 微入口委托该 runner，其 build/install 和历史记录汇总入口仍保留。旧热回放或仅清 recurrent state 的实现/配置可从 Git 历史恢复，不作为后续性能协议。

缓存条件变化需要新测数据。此前真实模型运行依靠自然权重/算子访存造成的 cache 置换，没有逐调用 flush 或证明每条 state cache line 均冷；此前 cold_state 微诊断又只清了 recurrent state。两者都不足以满足新的 cold_all 口径。旧数值和哈希不改，待重测前不将旧图表作为 cold_all 论文结果。

## Base 与原始 GPU decode 的对应关系

核对源码为 [kda_triton.py](../../../../python/sglang/srt/layers/attention/linear/kernels/kda_triton.py)、[fused_sigmoid_gating_recurrent.py](../../../../python/sglang/srt/layers/attention/fla/fused_sigmoid_gating_recurrent.py) 及 [fused_norm_gate.py](../../../../python/sglang/srt/layers/attention/fla/fused_norm_gate.py)。

实际 decode 路径是 fused_sigmoid_gating_delta_rule_update，不能用另一个 fused_recurrent_kda 的 BV=8 配置替代。这里原始 GPU 路径 BK=128、BV=32、NV=4、grid=(1,4,B*H)，因此 CPU Base 每 head 四个 value32 任务是正确移植的任务结构。每个 GPU program 内都会加载 q/k/gate/beta，做 q/k L2 norm、gate/beta 和 state 更新；Base 在每个 tile 内调用 operands() 的四次重复有原始依据。

逐项检查结果：

|项|核验|
|---|---|
|任务映射|job→request/head/value tile，四个 tile 覆盖 V=0..127，输出与 state 行互不重叠|
|state 布局|CPU [slot,H,V,K] 与 GPU o_v*K+o_k 一致，无 V/K 转置错误|
|q/k|L2 norm 的 epsilon=1e-6，q 再乘 1/sqrt(128)，scale 没有重复或遗漏|
|gate/beta|softplus 阈值20，gate=-exp(A_log)*softplus(raw+dt_bias)，beta=sigmoid(raw_beta)|
|recurrence|先按 K 衰减 state，再做 prediction、delta、rank-one update、最终 output|
|数值边界|short-conv 输出 BF16；recurrence 输出 BF16 再进入 RMSNorm；两种设计均保留|
|三阶段顺序|conv→recurrence→norm 各有隐式 barrier，后阶段不会读取未完成数据|
|状态与 slot|adapter 拒绝 inactive/padding，native 拒绝重复 active slot，独立检查覆盖倒序和非零 slots|
|临时数据|固定栈 scratch 与 caller 复用 workspace；未观察到调用内持久扩容|

GPU program 中 state tile 是逻辑寄存器 tensor；CPU Base 把它映射到固定16 KiB栈 scratch，因此确有本地 scratch 多遍读写。这属于 CPU 移植的数据消费实现差异。Base 对 recurrent state 每元素仍读一次、写一次，未人为增加整个 state 的重复 DRAM I/O。prepacked constants/FP32 short-conv 等公共工程修复也由两种设计共享，没有算作 Native 的独享收益。

不同任务粒度的并行收益随 B/P 变化是正确实现也会发生的现象；不能仅因收益不恒定就判定 baseline 错误。此次未发现漏任务、错误 shape、state 方向、gate、q scale 或精度边界问题。没有在 GPU 硬件上运行 Triton，因此“数学正确”不等于 CPU/GPU 每个浮点归约逐位一致。

## 独立数学验证

[bench/verify_decode.py](../../bench/verify_decode.py) 用密集 Torch 张量方程构建参考，不调用 native 的 operands/tile32/rows。保留原 FP32 short-conv 与 BF16 边界，recurrence/norm 使用 FP64参考。事先固定 state 的 rtol/atol=2e-5，输出 rtol=1/128、atol=1e-3，conv state 逐位比较。

覆盖真实 B1 fixture、合成 B1/2/4/8/16、softplus 阈值附近和极端 gate、有界 gate、optional bias、两种 conv state stride、非连续投影输入和非零倒序 active slots。B8 另覆盖32/48/64/80 worker 的静态任务划分。共20个 Base/Native检查：
- Base/Native 的 output、conv state、recurrent state 全部逐位一致。
- 冷缓存准备前后全部逐位一致，workspace 计数不增长。
- 相对独立参考的最大 state 绝对误差 2.384185791015625e-7，最大 BF16 output 绝对误差 0.00048828125。
- 不对齐范围边界、重叠范围合并、inactive slot 拒绝和单次完整 C++ 时钟记录检查通过。
- production serving hook 无模型导入检查通过，修改后的 Python/Bash 语法检查通过。

本轮是功能检查：Docker 中仅用 CPUs116–119，PASSIVE、KMP_BLOCKTIME=0，worker 数用于检验任务划分；不将其解释为32/48/64/80个物理核的性能数据。模型加载=0、性能样本=0。[functional.json](functional.json) 保存全部数值、冷缓存事件及源码/.so 标识，[runtime_probe.json](runtime_probe.json) 保存摘要和执行范围。

Docker 内复核入口：

```sh
/opt/.venv/bin/python /workspace/research/kda_system/bench/verify_decode.py \
  --out /workspace/research/kda_system/results/decode_cold_audit_20261208/functional.json
```

## 派发成本可以怎样处理，是否必须重跑

实际 shape/stride 的 BF16 BMM 后端已用未计时的 oneDNN verbose 调用确认，见 [onednn_runtime.log](onednn_runtime.log)：oneDNN 3.12.0 的 brg_matmul:avx10_1_512_amx，OpenMP runtime budget=48，输入为 [2,8,128]×[2,128,4096]。该日志只用于识别后端，其中自带的 execution time 不是性能样本。它不报告 primitive 内部实际参与的 team size。

OpenMP dynamic 原先读回就是0，本次配置入口也显式设为 FALSE。关闭 OMP_DYNAMIC 限制 runtime 的动态线程调整，但不能禁止库显式请求不同的 parallel team。MKL_DYNAMIC 是 MKL 的设置，不能据此保证这条 oneDNN matmul 始终使用完整 P-worker team。

已有[常驻 worker 诊断](../persistent_workers_20261208/REPORT_CN.md)支持：
- 共享 iomp、预创建及绑定 worker 已消除新的线程创建；MODE=0仍允许 inactive worker 回到池中。
- KMP_HOT_TEAMS_MODE=1 在严格 THREAD_LIMIT=P 下曾不能恢复完整 team，不能当成已验证可用的解决办法。
- 把 BMM 套在完整 team 的 master 区域的 guarded 对照，在 P48 使 BMM+KDA 更慢，不能只引用 KDA 的改善。
- 当前约26–28 μs的 P48 BMM后入口成本会稳定复现，简单重跑同一协议不会消除它。

因此没有证据支持“这项成本在代码上无解”，也没有已验证的配置能让它归零。可继续做有明确成本归属的 BMM/team 实现改进，例如让前后阶段持续使用同一 worker 调度结构；这需要保留 BMM 投影效率并记录整个区域的成本。当前没有实施这种新优化或宣称收益。

若完整 C++ kernel 是论文边界，真实派发/同步必须计入。Base/Native 在同核数下共享缓存准备、runtime 和前置 BMM，可以公平直接配对；公共固定成本仍会稀释相对收益。若另量纯工作段，则需明确改名为计算分段，不能替代完整 kernel。

重测是因为引入了 cold_all 协议，而不是用 re-run 挑掉慢样本。需要替换的两个既有扫描共8个独立负载点：P64/B1/2/4/8/16，以及 B8/P32/48/80，P64/B8共享。不同核数只能在相同冷缓存、输入、公共runtime、计时和绑定协议下比较；不能仅重测48核后与旧自然缓存32/64核拼表。本轮停止在代码和正确性复核，没有自动开始这组矩阵。

生产 SHA：

```text
native/decode.cpp  2d31376553591f80f3ca5d226401bbfa13ae4ac73d04e11a7d59cc8143143c8e
production .so    d233b341504687fc2a4d89a96e41994d91c634bff6aa6199abbd2833569aedc7
```
