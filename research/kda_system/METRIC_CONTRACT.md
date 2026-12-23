# 当前 KDA 指标口径

优先级和采样数量服从 EXPERIMENT_STANDARD_CN.md；指标口径不要求额外实验，不要求补齐未授权矩阵。按当前任务需要报告可测项，缺项为 N/A。

|字段|计时范围|
|---|---|
|prefill_kernel_ms|Layer 1 recurrence core；排除 conv、gate/beta、gated norm、投影|
|prefill_operator_ms|完整 prefill KDA 算子：conv、gate/beta/prefix、recurrence、gated norm；排除投影|
|decode_cpp_kernel_ms|当前 decode kernel 主指标：C++ forward 从入口到全部阶段结束；含参数检查、conv/SiLU、gate/beta/QK norm、recurrence、gated norm、OpenMP 派发/同步；排除 Python route、torch.ops/C10 入口与返回、投影|
|decode_operator_ms|完整 decode KDA 算子及外层 dispatch；保留历史计时边界，用于调用路径分析；排除投影|
|layer1_ms|完整 decoder layer 1，含投影、KDA、残差、norm、MoE|
|model_forward_ms|同步完整 model.forward|
|e2e_prefill_ms|客户端提交到首 token，取本 cohort E2E 排名中间请求|
|e2e_decode_ms|相同中间请求从首 token 到完成|
|e2e_total_ms|本 cohort E2E 中位请求完成时延|

2026-12-08 按用户要求，新的 decode kernel 主表使用 decode_cpp_kernel_ms。Base 和 FuseRow1 都已打平为一次 C++ forward 调用，两个端点覆盖 Base 的全部三个阶段或 Fuse 的融合阶段；只取两次整体时间戳，不扣减 barrier/派发、不用已有多阶段 profile 代替主时钟。时钟结果存固定线程本地缓存，在 model 计时结束后读取，无每步 timing Tensor 申请。外层 decode_operator_ms 同时保留；旧表未采 C++ 主时钟，保留原标签，不与新口径混用。常规 decode benchmark 默认启用；诊断替代库默认关闭，禁止混合。

Decode 主表中的 kernel 包括完整 conv→prepare→recurrence→norm，不能与 recurrence-only 指标混称。B>1 的 kernel/layer 是一次实际 batch forward 的时延；E2E 是中位请求时延，两者不能直接相除作占比。Decode 默认用同一请求内实际 DECODE 步的均值，首步 EXTEND 不计入 decode 均值。Prefill 模型收益是 model_forward，不能称作完整请求 E2E。

每组直接 A/C/A 比值为 (A1+A2)/(2*C)，配置内取配对比值中位数；绝对时间分别展示，不用绝对中位数相除替代配对。A/A=(100*abs(A1-A2))/((A1+A2)/2)，如实报告 median/max，不删样本、不自动重跑。不同核数属于独立配置比较，应明确标注。

输入 IDs、实际 batch/步数、state 输出验证、workspace 扩容与 pool miss、源码/二进制/镜像/模型版本和环境清理记录都保留。公共工程修复两端一致，不能计为设计收益。

2026-12-23 公共浮点环境：所有 CPU 对照的实际计算 worker 统一 FTZ/DAZ（MXCSR 0x8040），设置和前后审计均排除在上述时钟之外；关闭仅用于明确标记的诊断。G/V 原有内部保护不能用 ambient off 标签解释为 recurrence 内关闭。未统一环境的外部 kernel 历史结果不得将次正规数慢路径计为架构收益，适用范围见 results/prefill_float_env_20261223/REPORT_CN.md。
