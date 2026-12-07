# 优先实验与异常原因检查

需求来源：15e5ef17de，合入 e749d294da 已接受的整物理核隔离框架；底层采用 b494a92d1a 的 paper_clean 最新已修正实现。新研究分支 research/amx-kda-priority-checks-20261207，不覆盖历史实验。

本轮优先完成：
1. Private S3 / Shared policy=4 在 1K、2K、4K、8K、16K、32K 的同进程直接配对，3次独立加载，每加载5组、每臂5请求。
2. 8K/16K/32K 的 G→S3、G→S2、S1→S2、S2→S3、S3→Shared 直接配对。源码审计发现pv1排序会使实际32个owner不均衡；正式消融前采用BALANCED_OWNER_FIX_CN.md的独立graph入口，S1/S2使用现有budget policy1 W1/W8，先完成六长度新旧graph逐位比对和实际owner 11/11/10核验。8K每加载5组、16K/32K每加载3组，每臂3请求。记录各实现µs/token，并根据新数据判断32K趋势；若回落仍存在，追加16K/32K prep/consume及频率、可用硬件计数证据。
3. B1/B4 Decode 在32/48/64/80物理核的 Base→FuseRow1，3 replicate blocks，每核数每block独立加载，5组、每臂3请求。若B1增加核数仍稳定退化，再测按任务数裁剪OpenMP团队，保留B4对照及同步/频率证据。

全部代码、构建、统计、测试在Docker。每个实际计算物理核和4个服务物理核的全部SMT线程临时预留；结束/异常恢复。OpenMP ACTIVE、交错均衡绑核，前32 worker保持11/11/10；辅线程隔离；真实互异ShareGPT输入，准确标明数据来源。

A/A仅作透明记录，5%和10%通过组数均保留，不因单个尖峰停止或删除样本。数值、token parity、零workspace/pool miss等仍是硬要求。每个请求记录首token与最后token到达时钟，E2E三项选择同一个中位排名请求，符合METRIC_CONTRACT；无DECODE的prefill，其e2e-decode为0，加速比N/A。长文本/ShareGPT来源采用已冻结文件。

正式主计时不加入诊断插桩。每个加载按几何捕获一份真实Layer1输入，独立数值重放覆盖所有实现。所有原始数据、失败尝试及压缩前后SHA保留。裁决仅提出最终方案建议，完整EXP-1～5矩阵仍须后续按作者决策执行。
