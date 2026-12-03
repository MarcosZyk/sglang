# Decode kernel / layer 论文实验

固定64个物理核预算，B1/2/4/8/16，128输入/64输出tokens。只比较修复后的Base与最终FuseRow1，不做优化步骤消融或model/E2E收益表。

kernel指完整KDA decode融合算子（conv、preparation、recurrence、gated RMSNorm及同步dispatch），排除输入/输出投影；METRIC_CONTRACT中的recurrence-only decode-kernel仍是N/A。layer为同次实际SGLang decoder layer1完整inclusive forward，含MoE。

[完整报告](evidence/REPORT_CN.md) · [主表](evidence/decode_main.csv) · [论文图](evidence/figures/decode_speedup.pdf) · [LaTeX](evidence/decode_main_table.tex) · [核查](evidence/publication_check.json)。3次独立加载，各batch各3组A/C/A；不丢弃慢样本。未通过最大A/A≤5%的值只作为诊断。

所有程序、构建、验证、统计及绘图在Docker。服务器项目目录运行 `bash research/kda_system/decode_paper_20261203/run_campaign_host.sh`，依赖冻结的[decode实现](../decode_custom_20261202/PUBLICATION_CN.md)、SGLang CPU wheel、native库、模型权重和本轮frozen_runtime_inputs。prepare.py只派生测量driver/插桩，不修改native kernel。

campaign以root编排并做完整IPC审计，实际serving子进程使用1458538:495。所有batch/arm先预热两轮；主矩阵随机化batch/重复次序。prefill固定S3，生成首token后测量63次纯DECODE，表格给每步batch时延。

主矩阵完成后在同一Docker执行validate_64step.py、analyze.py、render.py。render.py输出封存交付包；源码和原始证据进入Git，大tensor与compiled libraries不打包。再次运行使用新的实验目录或独立聚合清单，避免混入额外加载。
