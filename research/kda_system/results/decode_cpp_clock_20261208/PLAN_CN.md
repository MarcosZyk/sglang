# Decode C++ kernel 计时边界验证

按用户要求将当前 decode kernel 主时钟移到 C++ forward。Base/FuseRow1 在 C++ 第一条业务检查前开始，到全部阶段结束、返回前结束，包含输入检查与OpenMP派发/同步。每次仅两个steady_clock时间戳，固定TLS缓存32条；model前重置，model计时停止后按选定层的调用序号读取，核验每步20个实际KDA调用。外层operator时钟继续保存，数据不可跨边界混用。无新增timing Tensor、无逐worker/逐phase探针，计算与并行方式不变。

只测B8/P64、L128/O64、H32/D128、iomp ACTIVE、S3，原严格隔离/全部SMT兄弟预留/显式逐核绑定。一次模型加载，Base/Fuse各2预热，三组A/C/A、每臂一次请求：13请求、567主DECODE步。预计3–5分钟，预算900秒；完成数值、实际负载/workspace、时钟和恢复核验即停止，不扩batch/core扫描、不因A/A重测。

Docker内只重建decode库。功能检查复用真实B8 fixture，clock on/off 的Base/Fuse从fresh相同state运行，output及conv/recurrent state逐位相同；记录固定缓存索引/count和无workspace增长。旧数据与旧分支保存，新指标decode_cpp_kernel_ms不冒称外层真实调用耗时下降。
