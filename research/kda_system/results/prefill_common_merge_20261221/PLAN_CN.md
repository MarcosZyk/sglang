# 共同 BRGEMM 合并后的 G→N→A

用户要求将通用incoming BRGEMM合并纳入N的基础工程实现，再测更新后的直接收益。只覆盖P64/B1/L4096/H32/D128，复用相同真实首层capture，零模型加载。

新节点：N=C64/W1/flags4（普通系数/solve与operand处理，incoming合并，总计3次BRGEMM/chunk）；A=C32/W8/flags3（同样合并，加寄存器/operand布局/C-W优化）。G仍为canonical GPU-flow V7，不改变其数学和staged划分。辅助模块节点相应为R=flags5、RP=flags3、A_no_P=flags5，使N/R/RP/A均以合并为公共底座。

bench/diagnose_prefill.py以common_incoming_merge=true选择新边界；旧配置缺省false，以保留旧报告的复现语义。native的flags4已在上轮分离实现中编译并验证，本轮复用build/native/prefill_pack_gemm_split的.so，不重新编译或覆盖canonical.so。

主采样仅G→N、N→A、G→A三条直接边，各3 A/C/A、每臂一次，共27主样本，一个回放进程。不重跑模块内部消融或其它负载。三条边的收益直接测量，不拼接/相乘旧结果。旧边界G→N=1.314×、N→A=1.706×只作历史参照。

计时和入口保持此前G/N/A对照：持久QKV/gate/beta/prefix输入逐臂覆盖，相同state reset均在C++时钟外；G的上游chunk64 prefix不计时。主时钟包含验证/output清零/完整recurrence/正常派发与结束同步，排除Python/C10、conv/gate/norm和reset。不采用decode cold_all。

先验证G新时钟与canonical入口逐位一致、N/A相对G满足已有finite/NRMS<=0.02、A与生产private pv1逐位一致，并新增N(flags4)与旧N(flags0)输出/state逐位核验。每次主调用核对本版本输出/state，workspace与G initialized bytes无增长。实际audit检查C/flags、CPU单核mask和32owner均衡分配。预留后两组各32物理核及全部SMT兄弟，辅助任务用前组。

会话预算600秒；采样与隔离恢复验收完成即停止，预计数分钟。全量保存27样本、配置、来源及恢复，不因A/A波动扩测、删点或改门禁。代码、节点定义与结果分提交保存，旧原始数据不改标签。
