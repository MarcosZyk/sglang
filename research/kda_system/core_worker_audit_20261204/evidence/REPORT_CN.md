# Vary 核数时，AMX 是否用满核数？

**不是所有核数、所有阶段都用满。**固定B1/H32、C32/pv2/privateW8时，S3有64份value任务。线程池确实创建32/48/64/80个worker，但80核只有64个worker执行AMX矩阵计算；48核虽然都有任务，尾部工作量不均衡。

## 直接证据

核查以核数扫描提交6aafbaab84为基准，在同一AMX Docker执行。重放原16K捕获输入，每档三次独立进程，共108次普通core调用、36次profile调用。原测量native库SHA逐项相同，既有性能表不改；新的operand helper复用冻结graph的卷积和gate阶段，q/k/v保留原storage/stride。与原完整graph的输出、KDA state、conv state在G/S3和四档核数下逐位一致。

原native的profile_prefill在实际OpenMP区域内部记录CPU、team/rank、prepare/consume调用数、线程CPU时间；每次都断言actual_workers等于线程预算。四档所有实际worker均绑定唯一物理核。

|核数预算|实际OpenMP worker|执行AMX BRGEMM的worker|没有head消费任务的worker|每worker的chunk工作量|最忙team的head数|理想任务均衡率|
|---:|---:|---:|---:|---|---:|---:|
|32|32|32|0|32个worker×1024 chunks|2|100.0%|
|48|48|48|0|32个worker×512 chunks, 16个worker×1024 chunks|2|66.7%|
|64|64|64|0|64个worker×512 chunks|1|100.0%|
|80|80|64|16|16个worker×0 chunks, 64个worker×512 chunks|1|80.0%|

理想任务均衡率只依据等成本head数量计算，不是PMU实测利用率。48核时16个worker处理1024 chunks、32个worker处理512 chunks；先完成的32个worker等最忙的16个结束。80核时额外16个worker进入OpenMP区域，执行初始化/释放及同步，但没有consume调用。

## 确认计算使用AMX

每次consume固定有三次BF16 BRGEMM，形状(M,N,K)分别为(64,64,128)、(32,64,32)、(64,128,32)，后两次累加。每个16K forward共32768次consume，即98304次BRGEMM；四档全部重复的总数一致，改变的是分配方式。

使用同一Torch CPUBlas BRGEMM后端，逐形状生成JIT，再在Docker里反汇编，三种实际kernel都含tdpbf16ps指令；原head库的consume路径逐次调用这三种形状。因此正consume次数对应的worker确实会执行AMX BF16计算。这里没有测退休指令计数或AMX busy cycles。JIT原始bin留服务器，名称、SHA和反汇编文本入库。

## 为什么CPU使用率不能代表AMX用满

普通native core的进程CPU时间除以墙钟，反映被调度运行的平均并发，包含OpenMP自旋、barrier等待及缓存停顿；80个线程忙不代表80个AMX单元在做矩阵乘法。下表只是CPU调度诊断，不作为新的加速比或AMX利用率。进程CPU时间还包含其他线程，CPU/wall时钟采样边界略有不同，短调用中比值可能略超过核数预算；任务核数以native内的实际调用记录为准。

|预算|G平均忙核数|S3平均忙核数|S3跨进程范围|profile内prepare+consume CPU时间/最慢worker循环墙钟|
|---:|---:|---:|---:|---:|
|32|30.53|29.42|28.75–32.10|25.48|
|48|46.25|31.12|30.84–31.63|25.60|
|64|63.65|62.23|61.41–63.77|50.45|
|80|76.94|68.26|66.02–68.28|52.67|

最后一列包含AVX-512与AMX计算以及profile时钟开销，仅用于排除显式等待后观察工作集中度，不是AMX平均忙核数。

即使32/64核所有worker都有AMX调用，整个loop也穿插AVX-512 preparation、三角求解、BF16 packing和state读写。不能据此说AMX执行单元全程100%饱和。当前容器perf_event_open返回EPERM，未直接测EXE.AMX_BUSY；本机Intel Xeon 6982P-C（family6/model173）的对应[Granite Rapids事件](https://github.com/intel/perfmon/blob/main/GNR/events/graniterapids_core.json)是event0xb7/umask0x02。没有更改容器权限或host设置。

## Decode和完整layer/model的边界

冻结decode.cpp中的FuseRow1使用AVX-512 rows<0,1>，没有CPUBlas BRGEMM或AMX tile计算。B1只有32个whole-head任务，32/48/64/80核预算下有任务的decode worker均最多32。额外核可参与完整layer/model其他算子，但不能算成decode recurrence的AMX利用率。

完整layer/model的投影、MoE、norm各有自己的任务粒度。本轮直接验证selected KDA recurrence；没有宣称完整model所有AMX算子全程满核。80核model更快也不能单独证明AMX全程用满80核。

核数扫描应写成physical core budget，并同时列出KDA active AMX workers：32/48/64/80预算对应32/48/64/64。64是此B1/pv2负载的任务覆盖拐点；更大batch、不同pv或不同head数会改变边界。

[核数扫描报告](../../core_scaling_20261204/evidence/REPORT_CN.md) · [原始计数CSV](worker_counts.csv) · [核查JSON](summary.json) · [JIT记录](isa/summary.json)。
