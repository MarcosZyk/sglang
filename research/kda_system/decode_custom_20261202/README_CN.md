# AMX KDA Decode 修复与定制实验

本目录将修复后的 GPU 三阶段 CPU 迁移基线（Base）和 CPU whole-head 候选分开。原decode保留作Legacy历史诊断；prefill固定为此前S3实现。

三次A3B模型加载、108个主cohort、783请求：Base→FuseRow1完整decode算子配对加速为B1 **1.438×**、B4 **1.386×**、B8 **1.364×**、B16 **1.326×**；等权几何平均 **1.378×**。这是选定layer累计31步的完整算子，不是独立recurrence计时。算子A/A均超过5%，结果仅作诊断；端到端总收益约0–1%，未证明稳定收益。

687条主数值对照通过，全部serving输出32 token IDs一致；旧实现连续链严格state NRMS<1e-5为58/60组通过。两组safe/FP32 history失败保持原始阈值与失败码；seed31/B16隔离证明差异来自conv BF16舍入，统一conv后32步state NRMS≤1.59e-8。详见报告及legacy_rounding_diagnostic.json。不能把旧路径严格连续对照写成全通过。

- 实现与边界：[THEORY_CN.md](THEORY_CN.md)
- 完整结果与局限：[evidence/REPORT_CN.md](evidence/REPORT_CN.md)
- 发布清单与复现依赖：[PUBLICATION_CN.md](PUBLICATION_CN.md)、[publication_check.json](evidence/publication_check.json)
- 构建：Docker内执行 build.py；prepare_runtime.py 生成隔离的serving插桩路由。
- 数值：Docker内执行 validate.py --seed 31/32/33；host执行 run_legacy_validation_host.sh。后者保留严格旧对照的失败退出码，并生成舍入定位证据。
- 冷缓存：host执行 run_cold_host.sh（PASSIVE）、run_active_host.sh（ACTIVE）。均持pipeline lock，暂停/恢复amx-explore。
- Serving：host执行 run_main_host.sh，三次模型加载、B1/4/8/16、Base/FuseRow1配对，128输入/32输出。32个request和state槽位容量仅用于确保B16一次准入，所有arm相同；实际测量batch最多16。
- 复算：Docker内执行 analyze.py、write_report.py；implementation_audit.py记录Torch张量分配和反汇编。

所有项目程序、构建、测试与分析都必须在AMX Docker内运行；Mac checkout只保存源码与证据。依赖同仓库此前的frozen_build_inputs、已验证native扩展和服务器模型。此研究overlay不提供新的GPU硬件计时。

主候选FuseRow1保持conv和core两处BF16量化点，并按更新后的state计算readout。readout-algebra/unroll2仅保留为可复现实验，不因微弱或不稳定的收益默认启用。B1/RV64只在冷回放中测量，主Serving仍用32个whole-head owner。

OP.forward的output别名调用端输出buffer，调用方须在下次覆盖前消费/复制。qkv/core参数是workspace，whole-head模式仅保证最终output、conv/state更新，不对这两份全局中间buffer写入结果。decode_route.py为同步caller缓存常量与每B的buffer；测试路由通过显式control启用，未替换无插件的原生产默认路径。

decode-kernel正式recurrence边界在whole-head融合中不可单独计时，因此七指标中此项N/A，完整decode operator另列。最大A/A未通过5%的数据为诊断结果。
