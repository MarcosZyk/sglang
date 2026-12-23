# 最后复核

以下计算和校验均在 amx-a3b-bench-isolated Docker 容器内完成，未新增性能采样或模型加载。

- 11 个修改/新增 Python 文件的 AST 解析通过；其后 export_float_env.py 仅修正比较方法的文字/元数据标签。
- raw_context.tar.gz 的实际大小为 1,625,731 bytes，与 raw_manifest.json 相符；SHA256 为 2e7cf3561be876962f372b76fcd7571983a004645e05de2f5ee0ca9a157e80af。48 个 archive entries，没有 .pt payload。
- 两个捕获层的 reference_0_0/0_1.pt、reference_1_0/1_1.pt 分别比较 off/on 输出与state，连续张量 view(torch.uint8) 后 torch.equal 均为 True：ordinal0 [True, True]，ordinal1 [True, True]。这是实际逐字节比较。
- 诊断计数阶段既有 bitwise 字段使用 FP64 转换后的 torch.equal，含义为数值逐元素相等；报告和 complete.json 已澄清，不把这个检查称作逐字节相等。原始计数和 source snapshot 保持原值。
- 本地 git diff --check 通过；PDF/SVG/PNG 的图像已检查，无遮挡或文字截断。

raw_context 的 source snapshot 是当次运行/导出代码，保留其原始哈希；后续文档修正和公共导出检查以本任务 Git 提交为准。
