# Decode P64 layer实验

问题：B1/2/4/8/16下，Base→FuseRow1完整KDA kernel在代表性A3B KDA decoder layer（layer_idx=1）中的比例及实测整层收益。不是全model收益扫描，不预设层收益必须为正。

沿用已推送kernel矩阵的P64物理CPU计划、iomp/hyper、固定P-worker公共AMX projection、BF16及FP32 state、相同128-token输入与O64请求，首个EXTEND排除。每KDA逐调用cold_all，Base/Native范围一致。

新指标 layer1_cache_excluded_ms = layer_ms - 完整缓存准备hook wall time。该hook包括slot读取、范围构造、ctypes准备、CLFLUSHOPT/fence及其元数据处理，不只是原preparation_ns中的flush library call。hook外不读取被flush的tensor数据、不prime team。正常投影、kernel/bridge、norm、输出投影、MLP及派发均计入layer。仅在测量层记录该hook，其他19个KDA维持原冷缓存协议；本次不发布含flush的外层model时钟。

一次模型加载，每B三组A/C/A、每臂一次请求，取63个实际DECODE步骤均值；总65请求含warmup，45个main请求。预算1200秒；完成五点数值/token、持久workspace、实际worker绑定、计时/冷缓存和恢复核验后结束，无自动A/A重跑、多block或额外核数扫描。

独立分支 research/amx-kda-decode-layer-20261208，旧已推送kernel数据及native数学实现保持原记录。计时支持先功能验证并单独提交，再启动采样。观察收益与Amdahl估计直接并列，低于测量波动时不夸大微小正收益。

状态：一次模型进程的五点、15组A/C/A已完成；Docker计时/数值/token/workspace/绑定/恢复验收通过，publication_accepted用于代表层描述结果。C++ kernel占层2.26%–2.85%，kernel收益1.155–1.568×，实测layer收益1.002–1.012×。多数层微小收益接近A/A波动，Amdahl假设与非kernel变化分开记录。详见REPORT_CN.md、verification.json；所有样本保留，无重测。所有运行、检查和分析在Docker中执行。
