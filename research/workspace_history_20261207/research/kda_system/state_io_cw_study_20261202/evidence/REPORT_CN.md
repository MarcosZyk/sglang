# State 维护成本与 C/W 联合延迟诊断（2026-12-02）

本轮：A3B layer1 已采集的4096-token recurrence core 回放，B1/H32/D128，pv2/R64，64物理 workers，private preparation。全部编译、运行与数据分析均在 Docker。没有修改生产 include/routing。

| 指标（项目合同顺序） | 本轮 |
|---|---|
| prefill-kernel | N/A：没有实际模型 serving forward / 请求 |
| prefill-KDA-layer | N/A：没有实际模型 serving forward / 请求 |
| e2e-prefill | N/A：没有实际模型 serving forward / 请求 |
| decode-kernel | N/A：没有实际模型 serving forward / 请求 |
| decode-KDA-layer | N/A：没有实际模型 serving forward / 请求 |
| e2e-decode | N/A：没有实际模型 serving forward / 请求 |
| e2e-total | N/A：没有实际模型 serving forward / 请求 |

本轮 main timer 是一次完整 recurrence-core API 调用，含 q/k normalization、prepare 和 consume、worker/caller 管理及输出处理；raw gate/beta 激活、投影、卷积、MLP、调度均在边界外。state reset 在 timer 外。不能把下文 core 回放时间改称 e2e latency。

## 设计结论

窗口 W 保留每个 chunk 的 state 打包、衰减和更新次数。它改变准备/消费访问的交错顺序，改善相邻消费的时间局部性，可能减少缓存层级间的重复搬运与恢复成本。应写“减少 preparation 干扰造成的 state/scratch 缓存访问代价”，而不是“把 W 次 state I/O 合为一次”或“减少每 chunk 的 state 读写次数”。

C32/R64 的显式 state 打包与衰减约占消费阶段27.7%，并且 state 打包对 cache conditioning 敏感；这支持将 state 维护作为设计动机。预热 state 后 W1/W8 的打包差距消失，完整消费差距仍在，因此不能把窗口收益全部归因于 state。

C 和 W 不是独立参数：C 增大降低每 token 的固定 state 扫描次数，也增加 preparation/solve/readout 二次工作；同一 W 的 prepared footprint 随 C 与 C² 增长。本轮 W8 夹测 GM 在 C16/C32/C64/C128 分别约1.114/1.088/1.015/0.991×。各格 A/A 最大值超5%门槛，仅作为诊断趋势，不是认证收益。

## 1. State 相关耗时占比

以下观察器在真实 prepare→consume 顺序中逐步骤计时，不是将上一轮独立热缓存 primitive 时间相加。每个 case 每进程4次独立 profile、3个新进程。单位 µs / worker / chunk；占比在每次观察器内计算后汇总。列中的独立中位数不要求严格相加。

| C / W1 | state pack | state decay | pack+decay | 完整消费 | pack+decay 占比 | 占比进程范围 |
|---:|---:|---:|---:|---:|---:|---|
| 16 | 1.88 | 1.17 | 3.05 | 8.60 | 36.0% | 35.4%–36.1% |
| 32 | 1.94 | 1.20 | 3.13 | 11.71 | 27.7% | 24.2%–28.6% |
| 64 | 1.95 | 0.97 | 2.92 | 18.24 | 16.0% | 15.8%–16.0% |
| 128 | 1.94 | 0.96 | 2.90 | 37.57 | 7.8% | 7.8%–8.1% |

state_pack 包括 FP32→BF16 转换和 transpose；state_decay 包括 FP32 乘法和读写。这里测到的是显式 state 维护算子成本，不能称为纯 I/O 时间。outgoing GEMM 还包含 state 累加读写，但也包含矩阵计算，不能将它整段计时再全部归为 I/O。

## 2. 窗口中第一次消费与后续消费

同一次 C32/W8 profile 按窗口位置区分，first 是每个窗口第一个 chunk，inner 是其余7个 chunk。所有 chunk 的 C/R、计算次数和数值语义相同。

| C32/W8 | state pack µs/chunk | 完整消费 µs/chunk |
|---|---:|---:|
| first | 2.46 | 12.94 |
| inner | 1.55 | 9.81 |

窗口首块更慢、后续连续块更快，支持“降低昂贵准备→消费边界所占比例”的叙述。W8 的首块甚至可能比 W1 更慢，因为第一份 prepared 数据等待更久。不能假设每个 chunk 都因 W 增大而加速。

## 3. State 缓存干预实验

C32；每进程每项4次随机顺序的 profile。正常为mode0；mode2 在每次消费前完整读取 FP32 state；mode1 用 clflush + mfence 将 state cache lines 驱逐。干预在消费分步 timer 外；完整 API wall time包含干预，因此控制组不是可部署的加速方案。全部控制组输出/state逐bit一致。

| State 条件 | W1 pack µs | W8 pack µs | W1 消费 µs | W8 消费 µs |
|---|---:|---:|---:|---:|
| 正常 | 2.04 | 1.70 | 12.45 | 10.57 |
| 预读 state | 1.53 | 1.55 | 11.78 | 10.35 |
| 强制 cache-cold | 6.22 | 7.51 | 15.79 | 17.17 |

预读 state 后，W1/W8 pack 都接近1.55µs，正常条件下的 pack 差距消失；强制冷 state 后，pack 增至6–8µs，原有 W8 消费优势也没有保留。证据说明 state cache residency 是影响消费效率的因素，但预读/驱逐也改变其它 operands 的缓存状态，不能从两个差值计算一个精确的“state 贡献百分比”。预读后剩余消费差距表明 state 输入读取并非全部机制。

PMU perf_event_open 在三个进程均返回EPERM（errno1），即使容器所见 perf_event_paranoid=-1。未更改宿主权限或内核参数，因此没有实测 L1/L2/LLC/DRAM 流量，不能给出“DRAM I/O下降x%”的结论。

## 4. 逻辑 state 访问量：C 能减少，W 保留

R64/D128 的 FP32 state S=32KiB。按最小 source-level operands 模型，每 chunk 至少：pack读S；decay读S+写S；outgoing累加读S+写S，合计5S=160KiB FP32逻辑字节。packed BF16 state 写S/2、incoming读S/2，再增加S，state相关最低合计6S=192KiB/chunk。实际 backend 可能有更多访问；这些是逻辑字节，不是 cache/DRAM counter 字节。

| C | 4096 tokens 的 chunk 数 | 每worker FP32逻辑访问 MiB | 64 workers合计 MiB |
|---:|---:|---:|---:|
| 16 | 256 | 40 | 2560 |
| 32 | 128 | 20 | 1280 |
| 64 | 64 | 10 | 640 |
| 128 | 32 | 5 | 320 |

同一 C 下所有 W 的上表完全相同。C32→C64 将这些固定 state 访问次数减半；W1→W8 保留次数，只改变它们在缓存层级上的代价。

## 5. 完整 core 的 C×W 联合延迟

无阶段插桩 main timer；每进程每格8组 baseline(W1)/candidate/baseline 夹测，每个位置是3次API调用的中位数；3个新进程。表为每格跨进程中位数，单位ms。A/A及每次raw burst完整保留。

| C | W1 | W2 | W4 | W8 | W16 |
|---:|---:|---:|---:|---:|---:|
| 16 | 3.899 | 3.714 | 3.469 | 3.306 | 3.565 |
| 32 | 3.664 | 3.455 | 3.362 | 3.461 | 3.489 |
| 64 | 4.640 | 4.351 | 4.391 | 4.091 | 4.471 |
| 128 | 7.113 | 6.000 | 5.815 | 6.431 | 6.291 |

以下比值由同一 C 的夹测配对汇总得到，不是上表独立中位数相除。先每个进程取配对比值GM，再跨进程取GM。

| C | W1→W8 GM | 进程范围 | A/A最大 |
|---:|---:|---|---:|
| 16 | 1.114× | 1.061–1.146× | 15.8% |
| 32 | 1.088× | 1.020–1.138× | 14.9% |
| 64 | 1.015× | 0.983–1.039× | 8.9% |
| 128 | 0.991× | 0.979–1.004× | 32.9% |

全部20个main contrasts的跨进程最大A/A超过5%门槛。绝对时间在进程间也有明显变化，不能认证精确最优点。诊断上C16/C32有窗口收益迹象，C64收益接近噪声，C128基本没有；在此实现/负载下不支持靠大C+大W持续降低latency。

## 6. C 与 W 的缓存耦合

每份 Prepared 的物理大小：P(C)=6CD+6C²+4D bytes，D128。private buffer = W×P(C)。实机L1D48KiB，L2 2MiB/core。不能只看 CW tokens，还要看 C² 项及额外 scratch。

| C | P(C) KiB | W8 buffer KiB | W16 buffer KiB | 固定256tokens所需W | 此时buffer KiB |
|---:|---:|---:|---:|---:|---:|
| 16 | 14.0 | 112.0 | 224.0 | 16 | 224.0 |
| 32 | 30.5 | 244.0 | 488.0 | 8 | 244.0 |
| 64 | 72.5 | 580.0 | 1160.0 | 4 | 290.0 |
| 128 | 192.5 | 1540.0 | 3080.0 | 2 | 385.0 |

C128/W16 单prepared buffer已约3.01MiB，超过L2；C128/W8约1.50MiB，再加PrepWork256KiB、RowWork144KiB、state32KiB约1.92MiB，尚未计入输入/输出与其它工作。C32/W8同样这些区合计约376KiB。即使 CW=256 固定，prepared buffer也随C增大，所以C/W必须联合调优。

## 7. 联合 latency 模型与适用边界

当前 private 实现是 prepare一窗→consume一窗，在同一worker上顺序执行。它提供phase batching，没有异步生产/消费重叠。对固定L、R、D，可用局部近似：

```text
Tcore ≈ Tlaunch + L·[ b + a/C + d·C + r(C,W)/(C·W) + e(C,W) ] + Tsync
```

a/C 表示state固定扫描与每chunk固定开销；dC表示prep/solve/readout的二次工作；r/(CW)表示每窗口昂贵边界被摊薄；e(C,W)表示缓存/布局/backend blocking带来的其它代价。private没有每窗口team barrier；shared preparation额外有大约ceil(L/(CW))次窗口barrier，Tsync另计。r和e并非常数，模型不能拿一个C点的收益外推所有C/W。

若仅将状态恢复代价r视为常数，W1→W的潜在绝对节省约(L/C)·r·(1−1/W)：C增大使它按1/C缩小。与此同时二次计算增大、prepared footprint变大，相对窗口收益通常更小。但C也会改变r和GEMM blocking，因此不存在严格单调保证；本轮数据支持下降趋势。

完整模型延迟还包含其它layer/operator与调度：应再加这些耗时。本轮没有测它们，不报告E2E收益。若未来实现真正异步流水线，稳态每窗口时间才可能接近max(Tprep_window,Tconsume_window)，还要加启动、排空、同步及缓存竞争；当前数据不能用来宣称已经获得这种重叠收益。

## 8. 复现与验证

验证共207组：每C的generic frozen window reference与各W在33/257/4096tokens上逐bit一致；C32额外对已交付修正版；profile/cache controls结果一致。不同C保留不同BF16 chunk边界，没有声称跨C bitwise相同。三个进程四种C稳态scratch增长均为0。

计时校准：单CPU8 steady_clock+mark bookkeeping约19.29ns/tick；9个phase约10个clock读取，名义约193ns/chunk。没有从phase数据中做扣减。它不涵盖多核preemption或所有observer扰动，因此phase比例仍是诊断估计。

计时时持有reports/servegen_evaluation/.pipeline.lock并暂停amx-explore，结束后已恢复。没有修改host CPU/kernel设置，affinity不预留host核心。

代码：research/kda_system/state_io_cw_study_20261202/build.py、bench.py、analyze.py、clock_cost.cpp。运行前应持有共享锁、暂停其它研究容器并用trap恢复。

```sh
sudo -n docker exec -e LD_PRELOAD= -u 1458538:495 -w /workspace amx-a3b-bench python research/kda_system/state_io_cw_study_20261202/build.py
# 三个新进程：--seed 31 / 32 / 33
sudo -n docker exec -e LD_PRELOAD= -u 1458538:495 -w /workspace amx-a3b-bench python research/kda_system/state_io_cw_study_20261202/bench.py --seed 31
```

完整源码/二进制/helper/trace/image SHA256、CPU、PMU拒绝记录、每次API调用、A/A、worker phase clocks和cache controls见summary.json及run_seed*.json。joint_latency.csv和consume_phases.csv可用于后续绘图/复算。
