# Decode scaling 异常的最小诊断

检查 B8/H32 的任务覆盖和实际 worker CPU/TID；复查隔离、SMT、OpenMP 绑定和计时内线程活动。保存原 B8 数据，不把当前异常曲线直接作为论文定稿。

先核对既有源码和隔离记录。针对已观察到的 80 核毫秒级退化，只运行 ACTIVE/PASSIVE 两个 80 核诊断配置，各一次模型加载、一组 A/C/A、每臂一次 128 输入 / 64 输出 B8 请求，Base/FuseRow1 各预热两次。启动在约 10 分钟内完成诊断；每档预算 900 秒。二者只改等待策略，共享隔离、绑核、输入、代码。若源码和这两个对照能解释问题则停止，不追加 replicate block。

诊断版 native 从当前源码生成在 ignored build/，仅添加任务 CPU/TID/team/affinity 记录并改 namespace；生产 native 源码和二进制不覆盖。任务 audit 只执行一次 FuseRow1 warmup 的 Layer1 DECODE，不进入性能主样本。正式诊断样本记录原生调用及 dispatch 时间，独立 sampler 在服务核 118 每 0.5 秒记录 scheduler 所有线程的 CPU ticks、CPU、affinity。插桩数据用于原因诊断，不直接替换论文主表。

完成情况：两次模型加载各一组 A/C/A 后停止；发现真实 P80 KDA 调用重建 16 个 worker，随后只追加相同 B8 BMM 形状/strides 的 P48/P64/P80 无模型生命周期功能检查，没有新增性能样本或扩大模型实验矩阵。功能检查、P80 等待策略对照和结论边界见 REPORT_CN.md。

host/容器启动和恢复用现有 run_isolated.sh；模型、编译和检查全部在 Docker。所有 sampler 与模型进程在正常、异常退出时清理，保留隔离恢复记录。实际出现的错误按范围修正，不重复无关负载。
