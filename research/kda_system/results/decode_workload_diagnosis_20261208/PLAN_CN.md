# 三个decode workload差异的定量核实

先检查已完成C++主表的全部直接配对、任务数量与硬件；再用真实B8 capture构造B2/B8/B16独立state，在Docker中进行短时C++热回放。仅P64的B2/B8/B16与P32/P48的B8五点，三个核数各一次隔离进程，无模型加载。iomp ACTIVE、原SMT预留/worker逐核绑定/隔离恢复，production源码与.so保持不变。

复用现有decode_cost独立诊断库：每region边界与每worker仅入口/结束两次时钟，不逐head/逐phase计时。生产Base/Fuse的完整C++时钟同时作为探针影响参考。每点每种Base/Fuse在steady和真实shape的前置BMM两种条件各24个固定记录，empty region同样记录；先8个固定预热，单轮交错，不repeat block，不自动扩测。诊断库输出及conv/recurrent state与生产逐位核验。

分析region关键路径：选最后完成worker，region=其入口延迟+自身工作跨度+最后完成到return；不把最晚入口全当串行dispatch。记录任务数/线程CPU/TID保留与探针对生产的差异。热回放只用于机制诊断，不覆盖论文服务数据。如它不能复现48核现象或解释生产差异，再只补有必要的真实服务阶段探针，不重扫矩阵。预期约3–5分钟（含构建与三档隔离/恢复），每档预算300秒。

机器为Xeon 6982P-C，单NUMA domain，L1D48KiB/L2每物理核2MiB/共享L3约504MiB；三个CPU编号区间是绑核顺序，不称三个NUMA节点。B16的20层state容量可超过L3，但模型其他访存也会置换cache；未测cache miss前不把容量当作已证实原因。
