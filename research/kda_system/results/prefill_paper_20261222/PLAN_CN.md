# Prefill三层主对比、消融与核数扫描

2026-12-22。当前授权范围：P64/B1，1k/2k/4k/8k/16k/32k，G→V的kernel/layer/model对比；同一负载G→N→A→V消融；B1/L16k/P32/48/64/80核数扫描。

## 统一口径与必要工作

主表和消融均从同一组真实serving请求直接采集三个时钟：首个KDA层的C++ run_out kernel body、完整代表decoder layer、完整model forward。G/N/A/V在同一graph wrapper内，G使用canonical GPU-flow V7，N=C64/W1/flags4，A=C32/W8/flags3，V保持A并做private pv2/RV64。G→V主表直接复用消融中的同一批pair，不独立重跑。核数扫描也采三个层次，P64/L16k直接复用六长度中的同一批G→V数据。

kernel时钟排除Python/C10与conv/gate/prefix/norm/projection，包含验证、共同output初始化、完整recurrence、派发和结束同步。layer/model保留真实上下游工作，trace IO位于model timer之后。preparation和消费均正常prefill，不套用decode cold_all。

上一轮kernel是冻结真实首层输入的回放，当前主表是实际model执行中的kernel。另仅对P64/L16k做一次原capture、原.so、原协议的G→V回放，核实历史口径是否保持；不把两种上下文的时钟混成一组收益。若差异明显，先按实际证据检查输入/二进制/时钟/派发/隔离，不通过择点、删样本或重复矩阵“修平”数据。

## 核数与worker

统一cpu_plan(interleaved)，预留全部SMT兄弟，优先后两物理组、每组最多32核。P64保留上一轮native .so（SHA256 27a3c65653d409b0eb2731d8d7c555c8d8d1e37e0334ad8473941ffb7329bfc0）及G .so；新graph和P80 placement修复库在独立ignored build/native/prefill_paper。

V固定pv2，最多64个value task。P32/48各有16/24个head team，部分worker串行处理两个head；P64有32个team。P80采用32个team并使用后两个物理组的64个value worker，另外16个worker保留公共入口/结束与正常全模型计算资源。避免原P80的40-team编号将部分片移到第一物理组；不把80核预算宣称为80个value worker。C/W、数学、精度与value_parts不随核数变化。

## 数量、预算与停止

P64只有一次模型加载。每长度四条边G→N/N→A/A→V/G→V，各3组A/C/A、每臂1次，共216主请求。warmup按geometry+variant去重，每个节点两次，不按每条边重复预热。P32/48/80各一次模型加载，仅L16k的G→V，各9主请求。没有P64额外模型加载、三block或A/A自动扩测。P64会话预算3600秒，各其它核数1800秒；预计总计约35–45分钟，实际异常仅追加必要定位。

构建/功能检查/性能/统计均在Docker。初始小输入核验新的graph桥接与旧G/N/A/V参考的output/conv/recurrent state；每核数模型退出后做一次不计性能的worker/task覆盖和A/V数值审计。warmup后核验真实BMM执行后的线程绑定。main输入token、EXTEND/B1/L、token parity、20个KDA调用、零workspace/pool增长逐次验收。

保存全部main样本、逐pair三层时钟、完整层/model组件、源码/二进制/输入标识、worker audit与恢复。G→V主表/消融/核数P64点的sample IDs必须完全一致。性能目标是正确且可解释，不预设单调加速或强制等于旧值；历史同口径差异和自然serving上下文差异分别列出。全部授权配置完成、验收和一致性核对通过即停止。
