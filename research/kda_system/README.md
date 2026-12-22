# AMX KDA 当前实现

实验执行规则见 [EXPERIMENT_STANDARD_CN.md](EXPERIMENT_STANDARD_CN.md)。优先级由当前任务决定，不预设 prefill/decode 顺序。默认每配置一次干净模型加载、3 组 A/C/A、每臂一次请求；已有数据或代码分析能够回答的问题不再测性能。没有多加载/多 block campaign 入口，没有 A/A 自动重跑门禁。

当前目录只保留一份实现：`native/` 为已验证内核，`runtime/` 为直接 SGLang adapter 和公共工程支持，`bench/` 为一次运行及环境清理工具，`inputs/` 为固定输入和启动计划，`results/` 为有明确状态的数据。构建产物统一写入忽略的 `build/`。旧代码在 Git 历史中，不在当前工作树保留副本。

## 实现和范围

当前Prefill完整主消融为G→N→A→V：显式common_incoming_merge=true，N=C64/W1/flags4，A=C32/W8/flags3，V保持A策略并做private pv2/RV64。N的合格工程边界和三模块设计见[当前设计](PREFILL_ABLATION_IMPLEMENTATION_CN.md)，P64/B1六长度结果与复现见[完整实验报告](results/prefill_full_ablation_20261222/REPORT_CN.md)。此前共同合并的4k对照见[历史单点](results/prefill_common_merge_20261221/REPORT_CN.md)，保持原配置与测量语义。

Prefill operand与incoming BRGEMM合并已支持独立opt-in开关，见[拆分结果](results/prefill_pack_gemm_split_20261221/REPORT_CN.md)：原flags0..3保留，flags5/7分别为寄存器开启时仅合并/仅operand优化。默认生产调用不变；本轮新.so在独立ignored build目录，避免覆盖已验证产物。

- Prefill 设计讨论见 [设计拆解稿](PREFILL_DESIGN_BREAKDOWN_CN.md)，三次增量与代码边界见 [实施方案](PREFILL_ABLATION_IMPLEMENTATION_CN.md)；N→A 三模块的 opt-in 实现与单负载实验方案见 [实施记录](results/prefill_module_ablation_20261221/IMPLEMENTATION_CN.md)：共享 `prefill_core.inc`，`kda_prefill_ablation.run_out` 支持 C32/C64、W1/W8 与寄存器/operand 策略；默认 serving 标签保持。G 为修复 workspace 的 GPU-flow V7；S1/S2 为固定 head owner 的 C32、value=1、W1/W8；S3 为私有 C32、value=2、W8（P64 默认）；Shared 为按核心预算分配 value 任务、共享 preparation 的 policy4。保留 S64 参考模式。Shared 是可选方案，不将其宣称为所有负载均快于 S3。
- Decode：仅保留 Base 三阶段与 FuseRow1 整 head 融合；已移除 Row1/Alg2/FuseAlg2/Team64、capped 和 T8 实验入口。
- 两端共用 FP32 short-conv、activation pool、MoE workspace、均衡绑核。runtime 直接调用当前算子，不再安装旧 cooperative/graph runtime 后覆盖。
- 支持同步 TP1、SGLang CPU 0.5.22、A3B H32/D128、BF16 输入、FP32 recurrent state，普通 EXTEND/DECODE；decode B1/2/4/8/16。speculative、track-state、ReplaySSM、prefill graph 不在已验证范围内。

完整G→N→A→V的长度消融使用study=flow_value，共同incoming合并。V通过同一opt-in executor执行C32/W8/flags3/private pv2；两个value片使用同物理组worker，保留A的head owner映射。六长度的一次真实捕获/回放及计时边界见[本轮方案](results/prefill_full_ablation_20261222/PLAN_CN.md)。构建可用native/build.py --only kda_head_reuse_20261202 --output-root指定独立ignored目录，保护已有.so。

## 构建和执行

所有构建、功能检查、实验必须在 Docker 中执行。保留的镜像为 `sha256:803a155b27835721da96406a79bd12be027adb72eefacf7e2262a21239504503`；AMX 主机项目挂载到 `/workspace`。

```sh
python /workspace/research/kda_system/native/build.py
```

一次实验配置必须明确 `question`、`time_budget_seconds`、`stop_when`、`cores` 和最小 `jobs`。没有默认负载矩阵。显式提高采样数量需在 `sampling_reason` 说明实际需要。隔离控制器必须保持运行；给容器分配所用物理核的全部 SMT 兄弟，worker 仍只绑一条逻辑核，辅助服务另占保留核。

`bench/run_isolated.sh` 在 AMX 宿主机编排一次 Docker 运行，自动启动隔离控制器、运行后停止并验收恢复。它不发起实验队列或重复配置。也可以在已经准备好的隔离容器中直接运行：

```sh
taskset -c CLIENT_CPU_FROM_CPU_PLAN /opt/.venv/bin/python /workspace/research/kda_system/bench/run_once.py --config CONFIG.json --dest RUN_DIR --isolation-dir ISOLATION_DIR
python /workspace/research/kda_system/bench/analyze.py RUN_DIR/load0
```

已有短输入和冻结输出保存在 AMX 的 inputs/fixtures，标识见 inputs/fixture_manifest.json；功能复核可用 bench/verify_package.py --reference inputs/fixtures/reference_outputs.pt。

一次运行包含必要的 workspace 预热，计时后停止自己的服务、清理无引用 IPC；异常或用户停止同样清理。结果是否完成在清理之后写入。禁止把功能检查的时钟作为性能收益。

可选配置 `openmp_runtime: "iomp"` 会在服务启动、Torch 导入之前预加载容器已有的 `/opt/.venv/lib/libiomp5.so`。现有 `bind_ordered` 预创建并逐核绑定 worker；小 team 的空闲 worker 留在可复用池中。Base/FuseRow1 共用该设置，BMM 保持正常并行。默认仍为 `gomp`；当前 B8 线程生命周期和性能验证见 [常驻 worker 报告](results/persistent_workers_20261208/REPORT_CN.md)。

Decode kernel 后续性能采样强制 `decode_cache_policy: "cold_all"`，在每次 C++ 调用前清 active state、投影输入、常量及 caller workspace，flush 不计入 C++ kernel 时钟。外层 operator/layer/model 时钟包含显式 cache 准备，不作为正常 serving 收益引用。独立数学核验与协议实现见 [decode 冷缓存审计](results/decode_cold_audit_20261208/REPORT_CN.md)；旧 decode 数据未经逐调用冷缓存控制，不能重标为该口径。

当前decode论文配置显式启用 fixed_projection=true，使用公共固定P-worker AMX gate projection和iomp，避免前置oneDNN按shape缩小team后再由KDA恢复P。每B的20个真实gate模块在warmup与原oneDNN逐位检查；weight pack与输出buffer持久复用，main增长为零。只适用已验证的A3B/TP1/B1/2/4/8/16普通DECODE路径；前置修复由Base/Native共用。结果和边界见[冷缓存kernel主表](results/decode_cold_topology_20261208/REPORT_CN.md)，原因证据见[派发修复报告](results/dispatch_topology_20261208/REPAIR_NOTES_CN.md)。

Decode layer实验可额外启用 decode_layer_clock=true（同时启用decode_cpp_clock和cold_all）。layer1_cache_excluded_ms从完整layer执行时间中排除完整缓存准备hook，包括slot/range构造、ctypes准备和flush/fence；正常projection、KDA/bridge、norm、输出projection、MLP及派发均计入。完整KDA operator也提供相同排除口径。原始含准备成本的时钟继续保留，不能拿旧preparation_ns事后推算该新指标。功能检查入口为bench/verify_layer_clock.py；该选项不修改native数学实现。

已有结果及使用限制见 [results/README_CN.md](results/README_CN.md)，清理来源和检查记录见 [CLEANUP_CN.md](CLEANUP_CN.md)，Prefill §4.2 设计拆解与消融评审稿见 [PREFILL_DESIGN_BREAKDOWN_CN.md](PREFILL_DESIGN_BREAKDOWN_CN.md)。
