# 优先实验：topology_smoke_p32_v1

最新 paper_clean 实现；A3B decoder layer1；全部运行/统计在Docker。结果仅覆盖本配置，不表示EXP-1～5完整矩阵已完成。
收益：臂内中位数→每组(A1+A2)/2/C→每加载组中位数→3加载GM。绝对毫秒另取跨加载中位数，不以绝对耗时相除替代配对收益。
A/A只透明记录，完整保留所有请求，无自动噪声中断或删样本。Decode使用冻结的互异ShareGPT输入，prefill使用已标明来源的ServeGen循环序列。
没有DECODE的1-token prefill，e2e-decode=0，收益N/A。Decode本轮测的是完整KDA算子，recurrence-only kernel未单独计时，写N/A。

publication_accepted=False；独立加载=热身/配置检查；主请求=0；forward窗口=0。
