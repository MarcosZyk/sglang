# Prefill N→A 三模块内部消融

固定 P64/B1/L4096/H32/D128。先通过现行 S2 的一次干净服务加载获取真实首个 KDA 层的 projected input；warm-only 的两次请求仅用于捕获与 workspace 初始化，不报告其性能。服务退出并清理 IPC 后，同一隔离会话里用六种配置进行完整 recurrence 的 C++ 回放。

N=C64/W1/flags0；R=寄存器系数与求解；RP=R+producer与incoming GEMM合并；A=C32/W8/flags3。另以 A_no_R 和 A_no_P 做关闭对照；RP 同时是 A_no_CW。六条直接边各三组 A/C/A、每臂一次调用，共54次主样本；全量保留，不删点、不自动扩测。

每次主样本重置为相同捕获 state，输出与 state 在计时后核对。主时钟在 C++ run_out 内覆盖验证、共同输出清零、prepare/consume 和正常派发/结束同步；输入准备、Python/C10、state reset 不计入。此轮为 kernel recurrence 内部设计分析，未测 layer/model收益，也未施加 decode 的 cold_all 协议。

共64个预建并逐核绑定的worker，后两物理组各32个，所有SMT兄弟保留；32个head owner分布为每组16个。无head内多核或共享preparation。先做同C逐位正确性和跨C NRMS≤0.02验收，再采样；计时中workspace增长须为零。完成六条边和隔离恢复验收后停止，预算1800秒。

累积增量受加入顺序影响；关闭对照衡量其余优化存在时的净作用，不能将局部收益相加或相乘归因。三个模块是寄存器循环组织、Vector→AMX operand/GEMM协同、C/W粒度与排序。
