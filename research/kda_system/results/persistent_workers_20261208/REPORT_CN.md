# 预创建、绑定并保留 OpenMP worker：实现与验证

可以保留 worker，避免 BMM 之后重复创建线程。当前方案让 Torch/BMM 和 KDA 共用容器已有的 Intel OpenMP runtime，启动时创建 P-worker team 并逐核绑定；BMM 使用较小 team 后，空闲 worker 回到可复用池，后续 KDA 再取回。48/64/80 核微诊断与 48/80 核实际服务中，记录到的 worker 身份均保持不变。

真实 B8 decode 中，FuseRow1 完整 operator 从 291.665→140.763 μs（48 核）、1511.918→146.131 μs（80 核）。BMM 保持普通并行调用，没有把重建成本移到计时外，也没有采用此前使 BMM 变慢的 guarded 对照。仍有约 26/50 μs 的 parallel 入口调度成本，不能宣称所有 OpenMP overhead 都已消除。

## BMM 为什么能影响 KDA 的线程资源

worker 属于 OpenMP runtime，并不归 KDA 独占。每个 parallel region 可以请求不同的参与线程数，库也可按实际工作量调整并行度。OMP_NUM_THREADS 是默认 team 配置，OMP_THREAD_LIMIT 是上限，MKL_NUM_THREADS 是库的线程预算；这些配置都不保证线程永久存活。

此前配置始终是 OMP_NUM_THREADS=OMP_THREAD_LIMIT=MKL_NUM_THREADS=P，没有写死 64 核。旧 libgomp 路径在 BMM 后只保留 44/48、64/64、64/80 个原 KDA worker，后续分别新建 4/0/16 个。这里记录的是存活 worker 数，不是 BMM 内部实际 team size。此前[定量诊断](../decode_overhead_20261208/REPORT_CN.md)已把异常定位在 parallel 入口。

本次固定的是 OS worker 资源与 CPU 位置，参与本次计算的 team 仍允许变化。没有另建一个与 BMM 争用物理核的 KDA worker pool。

## 实现

[openmp_config.py](../../bench/openmp_config.py) 在 Torch 导入前选择并预加载 /opt/.venv/lib/libiomp5.so。服务由 [run_once.py](../../bench/run_once.py) 的子进程环境启用，微诊断先 exec Python 再导入 Torch。现有 [bind_ordered](../../native/affinity.cpp) 创建 P 个计算线程、为每个 worker 设置单 CPU affinity。

配置为：

```text
LD_PRELOAD=/opt/.venv/lib/libiomp5.so
OMP_NUM_THREADS=OMP_THREAD_LIMIT=MKL_NUM_THREADS=P
OMP_WAIT_POLICY=ACTIVE
KMP_AFFINITY=disabled
KMP_HOT_TEAMS_MAX_LEVEL=1
KMP_HOT_TEAMS_MODE=0
```

MODE=0 允许缩小 team 后的空闲线程回到可复用池；MODE=1 在严格 THREAD_LIMIT=P 下曾出现无法恢复完整 P-worker team 的实际失败，因此保留 MODE=0。Intel 自动 affinity 在当前受限 cpuset 中也失败，改用已验证的显式 binder。Intel 提示 OMP_PLACES/PROC_BIND 被 KMP_AFFINITY 覆盖，实际绑定以单 CPU mask 与记录的 CPU 顺序验收。

[函数绑定证据](openmp_bindings.json)确认 Torch 和生产 KDA、affinity、审计模块共 34 项 OpenMP/GOMP 符号实际解析到 libiomp5.so。libgomp 仍因 DT_NEEDED 出现在映射中，不能据此误判为两个计算线程池。

生产 native/decode.cpp 和 .so 未修改。配置 openmp_runtime: "iomp" 为可选入口，默认 gomp 路径保留。验证范围是当前容器、Torch 2.14.0+cpu、A3B 的 B8 调用；本次没有重新验证完整 prefill 性能矩阵。

## 实际服务：完整 operator 与 BMM

固定原 B8/L128/O64、H32/D128、TP1、BF16 输入/FP32 state、均衡交错 CPU 顺序、ACTIVE。48/80 核各一次成功模型加载、一组 Base/FuseRow1 A/C/A，每臂一次请求、63 个实际 DECODE 步，首步 EXTEND 排除。64 核只作短微诊断，没有再加载模型。

以下旧/新 runtime 来自独立进程，使用相同逐 worker 插桩、负载与计时边界，属于公共运行时修复验证，不是直接配对算法收益：

|物理核数|旧 gomp FuseRow1 μs|新 iomp FuseRow1 μs|operator 降幅|旧/新 BMM μs|旧/新 BMM+operator μs|
|---:|---:|---:|---:|---:|---:|
|48|291.665|140.763|51.7%|117.761 / 91.088|409.426 / 231.850|
|80|1511.918|146.131|90.3%|115.804 / 100.217|1627.721 / 246.348|

BMM+operator 是两个测量区间之和，不等同于整个 layer/model latency。和旧 guarded BMM 对照相比，这次保留投影并行效率；该组合在两档都改善。

同一 iomp 进程内直接配对的算法数据：

|核数|Base 三阶段 μs|FuseRow1 μs|直接配对收益|A/A 描述性差异|
|---:|---:|---:|---:|---:|
|48|166.202|140.763|1.181×|1.841%|
|80|164.222|146.131|1.124×|0.357%|

Base/FuseRow1 共享 runtime 修复。没有自动门禁重测、删样本或额外 block。这些带分段插桩的诊断值没有覆盖原论文主表。

## 消失的成本与剩余成本

全部 189 个主 DECODE 步都记录实际 native parallel region：Base 每步 3 个阶段，FuseRow1 每步 1 个阶段。两档全部阶段均使用相同的 P 个 worker TID，新增 worker 为 0，CPU 顺序全部正确。这里的 P 是计算 worker 数，包含执行主线程，不是整个服务的总 OS 线程数。

新 FuseRow1 的完整时间轴，单位 μs：

|核数|发起 parallel 至最晚 worker 进入|最后入场至最后工作完成|最后工作完成至 parallel 返回|native 内其余部分|native 外 dispatch|operator|
|---:|---:|---:|---:|---:|---:|---:|
|48|25.739|61.905|1.181|24.398|27.540|140.763|
|80|49.839|46.707|1.201|22.168|26.215|146.131|

旧路径的入口时间为 164.987/1391.804 μs；新路径降至 25.739/49.839 μs。入口包含 team 选择、worker 唤醒/派发及到场同步，不能将整个区间称为 pthread_create 时间。保留 worker 消除了重建机制，fork/join 与 barrier 仍存在。

80 核比 48 核的尾段工作短约 15.2 μs，但入口多约 24.1 μs，最终 operator 仍多约 5.4 μs。因此现在是正常量级的调度与工作量权衡，而不是此前毫秒级线程重建异常；不能宣称当前曲线已单调扩展。

## 无模型微诊断与 64 核控制

沿用上一轮真实 B8 fixture 和 BMM shape/strides，每档一个隔离进程、每算法/路径固定 128 个生产 native 样本，另有 16 个分段样本。微诊断 state 更热，绝对时钟不能替代实际服务。

|核数|旧/新 BMM 后 FuseRow1 μs|新 BMM μs|旧/新组合 μs|BMM 前后新建 worker|
|---:|---:|---:|---:|---:|
|48|179.406 / 82.990|65.739|245.560 / 149.655|0|
|64|51.424 / 44.356|60.677|117.454 / 106.007|0|
|80|785.907 / 100.399|76.681|853.239 / 177.969|0|

64 核短控制未观察到退化。80 核微诊断 BMM 比旧 runtime 慢约 10.9 μs，但组合仍明显改善，没有只展示 KDA 的下降。

新 runtime 的稳态/BMM 后空 parallel region 为 7.168/37.617 μs（48）、8.666/9.115 μs（64）、8.146/73.871 μs（80）。空 region 没有 KDA 数学计算和 state I/O，仍直接显示较大核数的剩余 team 调度成本。微/服务成本不能视作同一个固定常数。

## 正确性、隔离与保存

所有构建、功能检查、采样与复算均在 Docker。物理核及全部 SMT 兄弟预留，每个计算 worker 单 CPU 绑定；服务辅助进程另占保留核。两档服务外部 userspace overlap 最大值均为 0，所有恢复无错误或 affinity mismatch。

三个微进程核验插桩 Base/FuseRow1 的 output、conv state、recurrent state 与同 runtime 生产版本逐位一致。普通/guarded BMM 在相同微输入上逐位一致，max abs error=0。[48 核功能记录](functional_iomp_48.json)核验 256 个任务和单 CPU mask。实际服务两算法及旧/新 runtime 的输出 token IDs SHA 相同；token 一致与独立数学/state 检查分别记录。主 DECODE 的 workspace 增长、activation pool miss 均为零。

P80 第一次启动在加载模型前发现新生 containerd 线程继承实验核范围，严格隔离检查终止，模型加载/性能样本均为 0，恢复通过。独立提交 cc5afda597 修复 Docker 设置完成后的线程登记缺口：重新捕获并迁移新生宿主线程，再执行原严格 audit。只有受影响的 P80 配置重新启动；有效运行明确名为 service80_retry。失败记录也保存，没有混入有效数据。

[summary.json](summary.json)含全部摘要、分段、worker 身份验收和同进程配对；[runtime_comparison.csv](runtime_comparison.csv)含独立进程的旧/新 runtime 对比；[raw_manifest.json](raw_manifest.json)索引全部原始样本、trace、配置、日志、失败启动、恢复及 ELF loader 证据，附 SHA。[构建标识](diagnostic_build_manifest.json)与[最终验收](final_sanity.json)记录 production 源码/.so 不变、锁释放、模型退出及归档完整性。自己的 loader 临时日志、原始功能记录副本和失败下载的空目录在归档后清理。

代码保存在 research/amx-kda-persistent-workers-20261208 分支；827ee055a9 为 runtime 实现提交，cc5afda597 为启动隔离修复。此前生产分支及结果保留。

Docker 内复算：

```sh
python /workspace/research/kda_system/bench/diagnose_decode_cost.py \
  --summarize /workspace/research/kda_system/runs/persistent_workers_20261208 \
  --service80-run service80_retry \
  --out /workspace/research/kda_system/results/persistent_workers_20261208/summary.json
```
