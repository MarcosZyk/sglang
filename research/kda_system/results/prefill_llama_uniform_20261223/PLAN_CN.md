# 修正 FTZ/DAZ 后的完整三层对比

问题：上一版 L/G/V 的模型收益受到 L 未开启 FTZ/DAZ 的影响。按原固定 P64/B1 六长度 setting 重新采集三层对比，确认各 KDA 层时延与完整 model 的变化一致。

配置：Kimi-Linear-48B-A3B-Instruct、H32/D128、BF16 公共接口；1K/2K/4K/8K/16K/32K。P64 使用后两个物理组各32核、worker交错编号，预留全部 SMT 兄弟，辅助任务放 support CPUs。沿用原正常 serving 缓存条件、相同输入/权重/公共模型代码和 G/V 二进制。

全部实际计算 worker 开启 FTZ/DAZ（0x8040），每次请求计时前设置、计时后核验；环境控制不进入 kernel/layer/model 时钟。L 使用原 GGML 算法和调度，G/V 原内部保护保留。graph 只加入固定20元素 C++ 时钟数组，正式区间外读回，方便解释代表 layer 与所有 KDA 层的差异。

一次模型加载，G/V 与 L/V 每长度各3组直接 A/C/A、每臂1个请求，共108个正式请求。只做必要预热及现有独立数值/移植验证，预计约15分钟，3600秒为运行上限。所有构建、验证、采样和分析在 Docker；开始前清理本组环境，结束后恢复并记录。主计时持久 workspace/pool 增长为零。

kernel 为 layer1 recurrence C++ body；layer 为完整 decoder layer1；model 为同步完整 forward，不是完整 llama.cpp 引擎对比。加速比取直接配对中位数，保留 A/A 和实际范围，不跨轮拼接。核实同请求20层之和、各层峰值、非 KDA 剩余区间、两个对照中 V 的一致性和与旧 G/V 的变化。波动不触发自动重跑；仅实际正确性或环境失败影响有效性。旧六长度表保持历史原值，新结果独立存放。

停止条件：六长度对比与上述验收完成即停止，不追加 ablation、core scaling 或 decode 实验。
