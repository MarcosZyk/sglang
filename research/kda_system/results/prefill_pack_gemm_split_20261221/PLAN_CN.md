# Operand / BRGEMM 拆分实验

问题：原N→A第二模块的收益有多少来自通用incoming BRGEMM合并，有多少来自针对AVX512/BF16/VNNI的operand生成、转换和布局处理？只回答这个问题，不扩展长度、batch、核数或其它模块。

固定P64/B1/L4096/H32/D128，复用上一轮真实层capture，不加载新模型。寄存器模块保持开启；在C64/W1（原R→RP位置）和C32/W8（完整A位置）测四条直接边：off→merge-only、merge-only→both、off→pack-only、off→both。两处共8边，各3 A/C/A、每臂一次、72主样本，一个回放进程。前两条直接量出先加入通用合并、再加入operand优化的收益；第三条检查独立operand作用，第四条核对组合效果。不能将跨边比值相乘或将百分比相加。

代码为同一prepare/consume及同一head executor。新增MergeIncoming模板参数，默认=Producer，原生产调用与flags0..3语义保留。新增mask4反转原merge=producer关系：寄存器开启时flags1=off，5=merge-only，7=pack-only，3=both。两次incoming使用同一份state B operand，已有p.rb/inter连续布局足够合并，无新增拼接buffer。pack模块保持原有direct incoming、tail weights、state/delta转换和布局优化的完整范围，不把它缩写成单个VNNI interleave循环。

编译与执行全部Docker；新.so只放ignored build/native/prefill_pack_gemm_split，保留原canonical .so。统一持久QKV/gate/beta输入buffer逐臂覆盖、state reset；所有准备在主时钟外。C++ body包含验证/output清零/完整recurrence/派发/结束同步，排除Python/C10、conv/gate/norm及reset，沿用上一轮口径。prefill不启用decode cold_all。

采样前验证新flags的部分chunk、stride、不等长请求/slot及真实capture；同C输出/state逐位一致，跨C按原NRMS<=0.02。每次主调用复核输出/state，persistent workspace增长必须为零。P64实际32head owner，后两物理组各16，64worker逐核绑定、预留全部SMT兄弟。运行前后由现有wrapper清理、隔离及恢复。

编译和必要功能修复预计数分钟；性能会话预算600秒。8边与恢复验收完成立即停止。保存全部样本和异常记录；不因A/A波动自动重跑，不追加性能矩阵。最终论文将通用BRGEMM合并单独标记，架构相关收益用merge-only→both直接对照表述。
