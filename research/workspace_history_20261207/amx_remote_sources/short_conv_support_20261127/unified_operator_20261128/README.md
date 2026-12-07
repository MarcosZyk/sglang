# KDA 统一 CPU operator（系统实现）

## 边界

`KimiDeltaAttention.forward` 保留现有输入投影和输出投影。两者之间，正常推理只调用一次 `torch.ops.kda_unified_cpu_v2.forward`。Python 仅传入已投影张量、模型权重、SGLang 的序列元数据及两类状态，不再逐步调度短卷积、gate/β、KDA recurrence 或 gated RMSNorm。

C++ 内保留五个计时边界：准备/权重打包、短卷积、gate 与 β、recurrence、gated RMSNorm。短卷积和 recurrence 目前从 C++ 调用已验证的 C++ 算子；gate 和 norm 在这个 operator 的 C++ 代码中调用 ATen。后续替换或融合阶段时，Python 接口无需改变。卷积权重全程保留 FP32，首次使用时在 C++ 中转置并按版本缓存。

`core_variant=0` 选迁移基线（C64/S64/O128/N64/P16）；`core_variant=1` 选现有 AMX 优化 recurrence（含 ragged prefill 的 balanced 分支）。正常插件默认选后者。`AMX_UNIFIED_PROFILE=1` 返回五段诊断时间；关闭时不生成计时张量。诊断时间不是七指标性能实验结果。

## 文件

- `kda_unified_v2.cpp`：统一 operator 及内部阶段。
- `build_v2.py`：Docker 内编译，保留二进制和 SHA256 receipt。
- `unified_runtime.py` / `sitecustomize.py`：SGLang 进程内接入。
- `validate_v2.py`：对现有分阶段 CPU 路径做输出及状态逐位比较。
- `smoke_serving.py`：A3B 的 B1、分块 B4 prefill 和 decode 系统验证。
- `kda_unified.cpp`、`build.py`、`validate.py` 及 `*_v1.py`：最初的迁移基线版本，供早期验证凭据复现。

## 启动与验证

所有程序均在 `amx-a3b-bench` Docker 容器内执行。生产路径需设置：

```text
PYTHONPATH=/workspace/research/kda_system/short_conv_support_20261127/unified_operator_20261128
AMX_KDA_UNIFIED_PLUGIN=1
AMX_UNIFIED_CORE=optimized
AMX_UNIFIED_SHADOW=0
```

`AMX_UNIFIED_SHADOW=1` 仅用于验证：每层先执行分阶段参考路径，保存输出和状态，恢复原状态，再执行统一 operator 并逐位比较。它会增加计算和拷贝，不能用于性能测量。

```bash
python /workspace/research/kda_system/short_conv_support_20261127/unified_operator_20261128/build_v2.py
python /workspace/research/kda_system/short_conv_support_20261127/unified_operator_20261128/validate_v2.py
python /workspace/research/kda_system/short_conv_support_20261127/unified_operator_20261128/smoke_serving.py --shadow
python /workspace/research/kda_system/short_conv_support_20261127/unified_operator_20261128/smoke_serving.py
```

## 当前适用范围

已覆盖普通 CPU BF16、对称 head dim 128、SiLU 短卷积、sigmoid gated RMSNorm、每请求单 token decode，并支持可变卷积窗口宽度、head 数及 safe gate。SGLang 的 speculative/verify、ReplaySSM、radix 状态快照、prefill graph、物理 padding 和非对称 head dim 会在状态更新前显式拒绝；这些模式需要补充各自的状态契约后再放开。

## 2026-11-28 验证结果

Docker 中的 16 组算子对照全部通过：两种 core、W=3/4/5、safe gate、prefix、A3B B1/B4 prefill 与 decode 的输出、卷积状态和 recurrent state 与分阶段路径逐位一致。关闭计时的调用另有两组对照通过。

A3B 真实服务的两种 core 各完成一次 shadow 和正常运行。每次运行均有 17 次模型 forward、340 次统一 operator 调用（每次 forward 的 20 个 KDA 层各一次；prefill 4 次，decode 13 次）。shadow 的 340 次逐位检查全部通过，正常运行没有执行参考路径。四次运行的生成 ID 一致。完整校验见 `results/final_receipt.json`；原始 trace 与各次状态见 `results/`。这些服务耗时含插桩或 shadow 额外工作，不用于报告性能收益。

同一份凭据也保存在服务器 `/workspace/reports/kda_system/short_conv_support_20261127/unified_operator_20261128/`。

第 1 个 KDA decoder layer 的新 operator 耗时剖析见 `results/layer_profile_v1/PROFILE_CN.md`；原始 trace 和完整分组数据在同目录。
