# AMX KDA prefill 三步消融

本目录建立独立的 G → S1 → S2 → S3 消融链：GPU 数据流的 CPU 移植 → C32/pv1/private W1 streaming → 固定 pv1 的 private W8 → 固定 W8 的 pv2 value 并行。所有 arm 固定同一 AMX decode，S1/S2/S3 固定已修正的持久 scratch 实现。

性能、误差、A/A 和 provenance 的完整结果见 [evidence/REPORT_CN.md](evidence/REPORT_CN.md)。构建输入快照、校验入口与复现前提见 [PUBLICATION_CN.md](PUBLICATION_CN.md)。

- build.py：从现有 common graph 生成独立派发，不改变默认 serving 入口。
- validate_replay.py：完整 graph 路由验证、真实捕获输入回放、C64 算法控制、预热后扩容计数。
- runtime_study.py / plugin/sitecustomize.py / run_serving.py：三次独立 A3B 加载内执行随机顺序 A/B/A 请求夹测，记录七指标、逐层阶段时钟与 output IDs。
- run_campaign_host.sh：仅用于远端主机 Docker 编排；持有 pipeline lock，暂停并恢复 amx-explore。
- analyze.py：Docker 内聚合，逐 triplet baseline 均值/候选，进程内中位，跨进程几何平均。

构建、运行、测试、统计必须在 amx-a3b-bench Docker 内。主负载为 B1/H32/D128、64 物理 worker、8192 输入/32 输出；不是完整 workload 矩阵。G 并非真实 GPU 硬件测试，第一步主对照含 C64→C32；同 C64 补充对照用于排除全部收益来自 C 的解释。
