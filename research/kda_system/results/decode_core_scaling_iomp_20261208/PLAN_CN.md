# 最新 B8 decode 核数扫描

已完成：四档各一次成功加载，全部采样、数值、绑定和恢复验收通过。结果见 [REPORT_CN.md](REPORT_CN.md)。

固定原 B8/H32/D128、L128/O64、BF16/FP32 state、TP1、S3 prefill、输入与计时口径。只报告完整 KDA decode operator，包含 dispatch，排除投影/layer/model。四档 P=32/48/64/80 均使用最新 iomp 常驻 worker 配置与相同生产 native；关闭逐 worker cost/task 插桩。

沿用原扫描每档一次模型加载、Base/FuseRow1 各两次预热、三组 A/C/A，每臂一次 B8 请求，取每请求 63 个 DECODE 的均值（首步 EXTEND 排除）。三组请求配对来自同一次加载，不是三个 block 或三个加载；不再发起重复核数扫描或 A/A 自动重测。预计四档约 15–20 分钟，单档预算 900 秒。

计算 worker 每物理核一个逻辑 CPU，容器预留全部 SMT 兄弟与辅助服务核；沿用均衡交错绑核、ACTIVE、NUM_THREADS=THREAD_LIMIT=MKL=P，iomp MODE=0、显式 native binder。每档运行前后清理、严格隔离与恢复验收；顺序执行并等到 wrapper exit 0 后才开始下一档。

保存全部原始时钟、数值/输入/输出核验、源码/so/library SHA、配置及恢复记录。已有相同 native 的逐位功能核验保留，数据复算在 Docker 内完成。问题回答且四档验收通过后结束，不扩大负载或增加层/模型实验。
