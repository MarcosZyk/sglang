# Decode 派发问题的修复与证据

P48/B8 的直接根因是前置 oneDNN BMM 实际使用44个worker，而KDA使用48个。OMPT的requested/actual和TID记录证明线程成员复用，team大小转换仍带来入场成本。四次短探针中，BMM后空region中位数28.678 μs（27.281–30.453），稳定空region6.188 μs。仅预建worker不等于保持相同team。

公共修复为[固定形状AMX projection](../../native/decode_projection.cpp)，对应BF16 [2,B,128]×[2,128,4096]，512个输出tile由P个固定OpenMP worker分配。caller按weight pointer/version预pack，并按B复用输出buffer，main不分配/释放这些临时结果。支持的B为1/2/4/8/16；Base/Native共用修复，不改变已验证decoder数学实现。

修复后P48的BMM和KDA均实际使用48个worker，BMM后空region中位数6.458 μs，稳定6.814 μs，剩余为正常派发/同步。P32/P64/P80同样验证P→P和单核affinity；THREAD_LIMIT=2P是inactive pool预留上限，实际team仍为P。P48的额外47个OS线程不属于当前OMPT team，500 ms观察期间均sleep且CPU ticks为零；loader也确认Torch OpenMP符号绑定至预加载iomp，不能把这些线程归因成抢核的libgomp队伍。

同进程、同捕获输入的原oneDNN/fixed projection对照包含前置投影和完整CPP，全部16对均保留：

|P/B|设计|原 projection+CPP 中位数 μs|修复后 μs|配对节省中位数 μs|配对收益中位数|
|--:|--|--:|--:|--:|--:|
|48/8|Base|191.486|127.817|57.678|1.461×|
|48/8|Native|172.044|110.467|57.535|1.513×|
|80/8|Base|220.574|135.900|82.425|1.591×|
|80/8|Native|198.161|115.903|82.005|1.719×|

这些数据用于确认公共修复没有把KDA的入场成本转移给投影；启用了诊断探针/OMPT，不能作为论文服务latency或Native独立收益。此前口头汇报的P48 Base196.690→129.290、Native176.491→112.533是同一16点的算术均值，与此处中位数口径不同。[mechanism_summary.json](mechanism_summary.json)及[evidence](evidence)保存逐次team事件、比较原值、状态和恢复证据。

探索中dist/linear barrier和额外串行层级都未解决实际team切换，拒绝；HOT_TEAMS_MODE=1及2P allowance只部分改善。最终选择保持同team的AMX公共投影，未将旧试验分支/探针算法导入production decoder。

功能核验两seed×五B共10项均与Torch oneDNN逐位一致，复用输出buffer见[projection_numerical.json](projection_numerical.json)。P32/P48/P64/P80的Base/Native输出及两类state、实际P-worker和单核CPU mask均通过。正式服务每batch的20个真实gate模块也逐位校验，所有main weight-pack/output-buffer/workspace增长为零。

生产标识：
```text
decode.cpp     2d31376553591f80f3ca5d226401bbfa13ae4ac73d04e11a7d59cc8143143c8e
decode.so      d233b341504687fc2a4d89a96e41994d91c634bff6aa6199abbd2833569aedc7
projection.cpp 3a2eef13f541a2cc5d5a39c2a3d565d95c8aafe862c674bc9c5a37e7647250ff
projection.so  9d25b815a9726007b045d6eab8c065ee2f76ef5111fc9ea2487c8f42bb02197d
```

物理分组与编号按用户提供的0–39/40–79/80–119。优先后两组各≤32核，SMT兄弟全部预留，后两组worker交错、前组排最后，helper放在计算核最少组。修改前后的配置都保留，不把跨拓扑/不同诊断环境的绝对时钟混成一次直接对照。

排除记录见[excluded_runs.json](excluded_runs.json)：validate_p80与一次构建时间重叠，latency作废，已由干净fixed_p80对照替代；正式P48第一次启动monitor绑旧119失败，零warm/main样本且恢复通过，修正为cpu_plan support CPU并传播后台失败后仅补P48。首次clustered/hyper还在setup遇到cpuset EBUSY，零样本、恢复通过；有界inventory刷新只用于setup，失败记录留在原始archive。

18个诊断run（含setup失败）、全部samples/OMPT/isolation/restoration、失败paper P48启动、最终canonical源码和配置已压缩保存于AMX的results/dispatch_topology_20261208/raw_dispatch.tar.gz，约17 MB。SHA与完整AMX路径见[raw_manifest.json](raw_manifest.json)。Git只保存紧凑证据，近1 GB隔离快照保留在raw archive。旧版本源码按status hash和独立research分支的Git历史恢复；当前只有一份canonical实现。

最终论文数据见[完整冷缓存kernel结果](../decode_cold_topology_20261208/REPORT_CN.md)。该主表关闭OMPT及每worker/head分段计时，四个有效模型进程、八个不同点、每负载三组A/C/A、逐调用cold_all，完整CPP时钟包括真实fork/join。所有恢复通过，均值及配对收益已标publication_accepted；四个孤立尾部尖峰保留，原因未定位，收益敏感性最大0.094%，不宣称尾延迟已被修复。
