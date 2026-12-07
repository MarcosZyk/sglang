# 临时缓冲复用后的 KDA 收益（2026-12-02）

以下七项指标来自同一轮真实 A3B serving。A1=私有 W1，A8=私有 W8，T8=共享 W8；下表三路均已修正为跨调用复用。
A3B layer1，B1/H32/D128、64 物理核、8192 输入/32 输出；实际为两次 4K EXTEND 与 31 次 DECODE。

| 指标 | A1 基线 ms（A8 对照） | A8 ms | A1→A8 | 进程范围 | A1 基线 ms（T8 对照） | T8 ms | A1→T8 | 进程范围 | 最大 A/A |
|---|---:|---:|---:|---|---:|---:|---:|---|---:|
| prefill-kernel | 10.999 | 9.644 | 1.139× | 1.107–1.166× | 11.083 | 10.546 | 1.067× | 1.032–1.091× | 13.1% |
| prefill-KDA-layer | 92.045 | 88.927 | 1.039× | 1.024–1.050× | 91.854 | 89.313 | 1.031× | 1.025–1.041× | 20.8% |
| e2e-prefill | 2756.310 | 2654.663 | 1.022× | 1.020–1.025× | 2734.776 | 2682.138 | 0.998× | 0.975–1.021× | 16.0% |
| decode-kernel | 1.439 | 1.457 | 0.984× | 0.959–1.007× | 1.445 | 1.437 | 1.005× | 0.989–1.024× | 16.5% |
| decode-KDA-layer | 54.357 | 54.314 | 1.002× | 0.985–1.025× | 54.418 | 53.854 | 1.005× | 0.998–1.012× | 13.1% |
| e2e-decode | 2355.648 | 2379.741 | 1.001× | 0.995–1.013× | 2371.502 | 2301.105 | 1.011× | 1.005–1.021× | 12.4% |
| e2e-total | 5060.332 | 5024.710 | 1.009× | 1.008–1.011× | 5106.459 | 4989.046 | 1.000× | 0.976–1.031× | 6.6% |

每次模型加载内，每个候选前后各执行一个相同 baseline 请求。三次独立模型加载，每进程四轮、每轮六组配对，组顺序随机；共 216 个主请求。每组先取四轮配对比的中位，再对三进程取几何平均。绝对毫秒分别取中位，不要求相除等于展示 GM。B1 每请求就是一个 cohort，E2E 三项保留同一请求的时钟。

本轮 prefill-kernel 的配对 GM：消除调用级申请/初始化/释放后，A1 为 1.002×、A8 为 1.012×、T8 为 0.986×；修正后 A1→A8 为 1.139×，A1→T8 为 1.067×。这些对照包含缓冲生命周期、布局与初始化变化，不能进一步拆成单一 allocator 成本。

## 消除调用级申请释放的直接效果

下表旧实现与复用版本在本轮同一模型加载中直接配对；包含消除值初始化、缓冲持久化与布局/生命周期变化，不能单独叫作 malloc 指令成本。

| 路径 | 旧 prefill-kernel ms | 新 ms | 旧→新 | 三进程范围 | 最大 A/A |
|---|---:|---:|---:|---|---:|
| A1 | 10.967 | 11.010 | 1.002× | 0.988–1.010× | 13.2% |
| A8 | 10.099 | 10.044 | 1.012× | 1.009–1.016× | 12.0% |
| T8 | 10.657 | 10.751 | 0.986× | 0.977–0.997× | 11.6% |

每组所有七指标、逐进程比值和逐配对 A/A 在 [summary.json](summary.json)；原始 [serving](serving/) 保留逐请求/逐层时钟与控制文件。12 个候选请求/配对关系，外加 24 个对应 baseline 请求。

## 单 head owner 到 value-only

| 指标 | 同代码 O1 ms | A1 ms | O1→A1 | 进程范围 | 最大 A/A |
|---|---:|---:|---:|---|---:|
| prefill-kernel | 12.927 | 11.192 | 1.162× | 1.106–1.202× | 31.4% |
| prefill-KDA-layer | 95.839 | 93.105 | 1.040× | 0.971–1.085× | 11.9% |
| e2e-prefill | 2819.640 | 2716.463 | 1.027× | 1.009–1.043× | 15.3% |
| decode-kernel | 1.428 | 1.461 | 0.989× | 0.978–1.013× | 11.3% |
| decode-KDA-layer | 54.063 | 54.344 | 0.996× | 0.982–1.017× | 6.7% |
| e2e-decode | 2340.842 | 2321.724 | 0.996× | 0.972–1.024× | 5.7% |
| e2e-total | 5137.773 | 5082.780 | 1.014× | 1.010–1.021× | 9.7% |

O1 与 A1 使用相同修正后的 core、输出路径和微内核质量，O1 的 pv=1、A1 的 pv=2。O1 仍使用 64-worker 并行区，B1/H32 有 32 个活跃 head owner，不能称为单独 32-worker 进程实验。

## 修正和验证

每个原生 worker 持久保留 PrepWork、各 RV 的 RowWork 和私有 Prepared 容量；调用线程持久保留共享缓冲、chunks、CPU/team 映射和 barrier。准备存储统一使用不做整块初始化的容量分配，必要的 coeff/tail/尾 chunk 清零仍保留。reuse_workspace=false 继续提供调用内生命周期。brgemm_release 仍每 worker 每次调用执行，第三方/输出 Tensor 的资源分配不被缓存增长计数覆盖。
core 共 240 次输出/state 逐位比对、完整 graph 84 次比对全部通过。预热后的 24 次交替配置执行新增缓存扩容为 0；主请求及 observer 请求共 222 个的输出 token IDs 全部一致。

## 独立 observer 阶段（单次 4K）

| 修正后路径 | preparation CPU sum ms | consume CPU sum ms | wait CPU sum ms | 最长 loop worker wait ms |
|---|---:|---:|---:|---:|
| A1 | 154.115 | 131.741 | 0.000 | 0.000 |
| A8 | 153.125 | 108.606 | 0.000 | 0.000 |
| T8 | 113.260 | 147.268 | 14.674 | 0.290 |

observer 每路径一次独立加载、1 次预热、2 个主请求，对应 4 次选定层 4K profile。阶段时钟有扰动，CPU sum 是全部 worker 的累计时间；最长 loop 的起点在各 worker scratch 获取后，并非共同时间原点下严格最晚完成线程。不得把阶段中位相加当作正式 wall-time 因果分解。

## 数据限制与复现

超过 5% 的 A/A 不满足项目正式收益门槛。没有通过门槛的数字用于本负载诊断，不能扩展为所有输入/batch 或论文正式 GM；prefill 修改也不能用于归因 decode/E2E 的全部差异。12月1日历史毫秒不与本轮混合汇总，消除分配的收益以本轮旧→新配对为准。

构建/执行/统计全部在 Docker amx-a3b-bench；测试持有 pipeline lock，暂停并恢复 amx-explore。

模型 revision：e1df551a447157d4658b573f9a695d57658590e9。镜像：sha256:803a155b27835721da96406a79bd12be027adb72eefacf7e2262a21239504503。
修正候选 SHA256：82b3c21d188f8098de206be3858afee83c4a69e5d5a1126c8720940a45c10372；诊断二进制 SHA256：ed9b12266187f9466c07ee056b73717ccc03f3d4834cd50f2736db21cb34784d。
源码与入口位于 research/kda_system/intra_head_allocation_fix_20261202；patch_and_build.py、build_serving.py、validate.py、run_campaign_host.sh、analyze.py。候选落地状态与原始候选 SHA 见 build receipt 与最终交付记录。

## 候选落地

已将修正应用到原 cooperative_head_20261130/cooperative_head.inc，并更新 intra_head_diagnosis_20261201/build_diagnostic.py 适配新的 scratch 和 mode=2 私有窗口。实际交付 include 又单独以不带逐 chunk observer 时钟的版本编译；新增 60 次输出/state 逐位比对通过，包括 reuse_workspace=true/false、RV128/64/32、尾 chunk、ragged 和共享窗口。计时使用隔离的未开启逐 chunk observer 时钟的诊断 core；构建源码与实际交付源码分别保留 SHA。

交付候选 SHA256：82b3c21d188f8098de206be3858afee83c4a69e5d5a1126c8720940a45c10372；plain 验证二进制：d0fb0c52c175fc887bfcaaa9e4a6b55ca3c8f624b4273d3a4fa70e4aa8b6025f。旧 core 的不可变源码/二进制副本保存在源码目录 legacy_core；测量时的 runtime 和 patch builder 分别保留为 runtime_study_prep_measured.py 与 patch_and_build_measured.py。未来 runner 使用同 SHA 的 legacy 副本作为旧实现。原始环境、输入 token IDs 与 payload/plan SHA 在 [environment.json](environment.json)。

A1/A8/T8 在同一加载内切换并完成预热，复用缓存可能保留已见过配置的最大容量；不能将本轮当作固定实现独立模型加载的实验。三种 worker observer 则各使用一个固定实现加载，CPU 阶段仅用于定位。

更新后的诊断生成器也在独立缓存目录完整重建通过；收据见 [diagnostic_builder_validation.json](diagnostic_builder_validation.json)。
