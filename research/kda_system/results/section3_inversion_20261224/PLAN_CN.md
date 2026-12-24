本次回答论文 Section3 新需求，不重跑 Section5 主表、消融、核数扫描或 decode。复用六长度真实首层输入，P64/interleaved、实际 worker FTZ/DAZ/RNE、全部 SMT 兄弟预留，在 Docker 做一次独立回放进程，不加载模型。

先采 G 原版/诊断版/G 的三组直接 A/C/A（1K/4K/8K/16K/32K），保留原 parallel_for 和 barrier，用 worker CPU time 分摊 s4/s5 原区间 wall time。诊断与原版逐位核验输出/state，插桩总中位数偏差须 <3%；未通过的长度如实保留为诊断未验收，针对实际原因修正，不挑样本。2K 只做分配审计。N/A/V scratch 读实际 vector capacity 与 prepared sizeof，另列对象字节、外部 prefix，不能套用文档预期值。

PMU 先在容器按实际计算核尝试标准 LLC 事件；无权限则记录失败，按文档降级到同口径 G/N 每 token 曲线。没有经过验证的 IMC/L2 编码不猜测流量。STREAM-style Triad 为 3×1GiB 数组，固定 2 次预热、10 次正式；FLOPs 是模型 config 与当前代码的算术校验，不作性能采样。

预计构建及整轮约 10–15 分钟，采样完成、正确性/零增长/隔离恢复验收后停止。原版 .so 保持不变，诊断库只在 build/native/section3_diag。保存全部样本和恢复回执。
