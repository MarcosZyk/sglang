# 第一版实施边界

生产 private C32 的 Prepared、prepare/consume 数学提取到 native/prefill_core.inc；原 public ABI 和默认配置保持。寄存器 solve32/64 移到共享 core，solve128/coeff 继续调用现有 cache_helpers。native/prefill_ablation.inc 是 opt-in 的全 head executor，不替换默认 serving 路径；参数在 region 外选择模板。每个 C 各保留一份 thread-local scratch，各 flags 共用，参考临时量在 warmup 后持久复用。

N 的系数自然共享 decay/weighted key；两个普通 SIMD dot 和行更新 solve 与优化实现保持 FMA/归约顺序。N 的 FP32 incoming/tail weights、state 转置与 BF16 delta 先独立 materialize，再转换/pack。安装的 CPUBlas pack 拒绝 full-N=128 布局，因此最终采用普通 BF16 双行交错循环，允许编译器向量化；不增加面板复制或人为函数屏障。所有 GEMM 仍使用 BF16 CPUBlas/AMX。N/A 都只打包一次 state，readout/update 共用 add=true。

R 同时切换 kc_coeff_regs 与 kc_solve_128；P 同时切换直接 producer、state/delta 转换布局及两次 incoming 合并；CW 同时从 C64/W1 改为 C32/W8。优化位 flags1=R、flags2=P；C/W 是 executor 的配置。模块内部各设计点不独立归因。

run_out 接收持久输出，C++ body 时钟覆盖共同 output.zero_()、prepare、consume 和 region 派发/结束同步。audit_out 为独立诊断入口，profile 模板不进入主采样。每个head内仍串行，无窗口屏障、共享 preparation 或多核 value 切分。

这轮不更改 decode 或公共 SGLang/BMM 配置，不启动旧大矩阵。结果只适用于固定 P64/B1/L4096 的 recurrence kernel 回放；后续论文主 ablation 仍需按最终确认的节点与负载重新配对。
