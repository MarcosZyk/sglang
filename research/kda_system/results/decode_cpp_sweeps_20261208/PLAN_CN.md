# Decode C++ kernel batch/core 扫描

沿用已验证的完整C++ forward主时钟，对GPU-design CPU Base与CPU-native FuseRow1直接配对；计算、并行、二进制、iomp ACTIVE及服务配置保持一致，阶段/worker诊断探针关闭，外层operator同时保留。

固定P64扫B1/2/4/8/16；固定B8扫P32/48/64/80。P64/B8使用本轮batch扫描的同一测量点，避免重复加载。四种核数各一次模型加载，按P64→P32→P48→P80串行执行；P64五job共65请求，另外三档各13请求，总104请求（32预热、72主请求）、4536个有效DECODE batch步。

Kimi A3B、输入128、输出64、H32/D128、固定prefill S3；max_prefill/workspace容量均8192，max_running_requests/cache均32，不随batch改变。每job三组A/C/A，每臂一次请求，63个有效DECODE步取均值，首步EXTEND排除。C++记录固定TLS、model计时后读取，包含参数检查、全部阶段、state访问、OpenMP派发/同步。

Docker内沿用全部SMT兄弟预留、worker单逻辑核绑定、独立服务核和原隔离/恢复机制。每档完成并恢复后再进入下一档；核验原始实际batch/步数、20次C++记录/step、workspace、输入/输出一致性、worker绑定、源码/二进制和恢复记录。复用已通过的数值检查，代码与二进制不变；若实际正确性/环境失败，只处理受影响配置，不因A/A或非单调曲线自动扩测。

预计约12–18分钟，每档预算900秒。完成两张C++ kernel表和对应外层表、全部原始归档/来源/恢复记录后停止；不追加layer/model主表，不扩负载/核数，不push。上轮B8/P64验证保留作独立历史记录，不代替本轮矩阵中的64核点。
