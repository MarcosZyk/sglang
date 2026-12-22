# Prefill完整G→N→A→V消融

问题：固定P64/B1/H32/D128，L=1024/2048/4096/8192/16384/32768，直接测G→N、N→A、A→V和G→V；确认三个设计增量及总收益随长度变化。

节点：G=canonical GPU-flow V7/C64；N=C64/W1/flags4（合并incoming）；A=C32/W8/flags3/full head；V=C32/W8/flags3/private pv2/RV64。N/A/V共用同一executor和数学core，V保留私有preparation并只切分value/state行；没有共享preparation或head/window屏障。P64两个物理组各32核，全部SMT兄弟预留；N/A实际32owner，各组16。V的tid=h及h+32各负责一个value片，保留A的owner映射，同head两片同物理组，64worker全部工作，各组32。

采样：一次隔离session，一次模型加载，每个长度只发送一次S2真实请求捕获首个KDA层的输入。模型退出并清理IPC后，一个C++ recurrence回放进程依次运行六长度，每边3组A/C/A、每臂1次，共216主调用/72pair。不新增多block、A/A门禁或自动重跑。

计时：完整C++ run_out，包括共同output初始化、正常派发/结束同步及所有recurrence；排除上游conv/gate/prefix、state reset、持久输入刷新和Python/C10。逐臂覆盖相同QKV/gate/beta/prefix，不使用decode cold_all。逐次检查完整output/state与各自参考逐位一致、计时区间workspace增长为零；G与native跨算法按已有finite/NRMS≤0.02验收，A/V逐位一致。V同时核对production private pv2。

构建：只构建private库，使用已有recipe，写入单独ignored build/native/prefill_full_ablation；canonical与上一轮binary保持。构建/语法/功能/采样/结果复算均在Docker。

结果：完整保存各长度raw samples/pairs、直接边中位比值所属的同一pair、worker audit、源码/二进制/输入标识和隔离恢复。总体latency列用各variant主样本独立中位数；加速比来自直接pair，不将latency列相除或将三步收益相乘。

停止条件：六长度四条直接边完成，正确性、增长、绑定和前后清理通过即停止。总预算1800秒（含唯一一次模型捕获）；不因已完成长度的A/A波动扩测。若实际正确性或环境失败，只修复并重验受影响路径。
