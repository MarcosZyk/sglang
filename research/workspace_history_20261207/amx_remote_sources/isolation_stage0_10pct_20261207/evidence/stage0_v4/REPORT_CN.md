# 整物理核隔离与 10% Stage0 门禁

本轮只验收 Stage0 的 8K prefill、B1/B4 decode kernel/layer；不表示 EXP-1～5 正文矩阵已经完成。
用户授权门槛：max A/A≤10%；median 单独报告，原 max≤5% 且 median≤2% 判定保留。
Stage0 publication_accepted=true。三次完整加载=true；675 个主请求、29025 个 forward 窗口；所有原始样本保留。

预留64计算物理核及4服务物理核的全部SMT线程，共136逻辑线程。计算仍为64个worker，前32个按既定CPU编号三组11/11/10绑定。独立根cgroup父/子排他标记均为1，外部可运行用户线程无预留核覆盖；终止状态Z/X单独记录，内核固定线程/不可迁移IRQ例外保留。
实验容器启用--init回收退出子进程；使用原镜像及原容器venv只读挂载，未改变原kernel。源码/二进制/image/model与冻结配置已核对；已观测样本跨arm/跨load token一致，主窗口workspace增长/pool miss均0；真实capture数值重放完成 3/3 次加载。

| 负载 | 指标 | 基线 ms | 候选 ms | 配对 GM × | 3-load × 范围 | median A/A % | max A/A % | ≤10% pairs | 原5%/2%通过 |
|---|---|---:|---:|---:|---|---:|---:|---|---|
| decodeB1_Base_FuseRow1 | decode_operator_ms | 0.105559 | 0.072753 | 1.4392 | 1.4309–1.4445 | 0.950 | 3.261 | 15/15 | True |
| decodeB1_Base_FuseRow1 | layer1_ms | 1.373136 | 1.335074 | 1.0258 | 1.0248–1.0268 | 0.816 | 2.993 | 15/15 | True |
| decodeB4_Base_FuseRow1 | decode_operator_ms | 0.123557 | 0.087506 | 1.4189 | 1.4053–1.4429 | 0.435 | 1.862 | 15/15 | True |
| decodeB4_Base_FuseRow1 | layer1_ms | 2.471767 | 2.430943 | 1.0172 | 1.0145–1.0188 | 0.705 | 1.608 | 15/15 | True |
| prefill8k_G_S3 | layer1_ms | 88.246794 | 73.872344 | 1.1955 | 1.1887–1.2008 | 0.241 | 0.808 | 15/15 | True |
| prefill8k_G_S3 | prefill_kernel_ms | 23.363748 | 8.426695 | 2.7812 | 2.7693–2.7907 | 0.642 | 1.850 | 15/15 | True |

CPU隔离审计共 181 帧。计算核SMT兄弟的10秒窗口平均 busy=0.0085%，单CPU窗口峰值=2.220%。这些是宿主采样摘要，不把单次时延偏差归因于特定进程。

实验结束后配置恢复 complete=True，原两个AMX容器cpuset与暂停状态恢复；新线程的临时继承限制已解除并单独记录。

paired.json内保存每组A1/C/A2以及每加载中位数，收益均为同进程直接配对，不跨对照相乘。Decode仍使用已标注来源的互异ShareGPT请求，非ServeGen原文。

原Stage0 v6的8K kernel max A/A为12.531%、layer为6.195%；这里的完整三加载结果与旧的部分加载诊断分开保留。
