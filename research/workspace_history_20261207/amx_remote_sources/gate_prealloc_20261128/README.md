# Unified KDA v5：当前 prefill CPU operator

v5 保留 v4 的 gate/β 与 gated RMSNorm 共享工作区，并把短卷积的四点 FP32 乘加、SiLU、BF16 写出放进同一 token/channel 计算循环。输入仍保持 BF16，卷积权重保持 FP32；状态保存最后三个原始输入。短卷积直接写独立 BF16 输出，不再分配完整 FP32 卷积输出张量。recurrence core、其余 KDA 阶段及 decode 实现与 v4 相同。此项仍定位为高效 CPU baseline 的工程优化。

Docker 内构建和验证：

```sh
/opt/.venv/bin/python /workspace/research/kda_system/gate_prealloc_20261128/build_conv_fused_v2.py
/opt/.venv/bin/python /workspace/research/kda_system/gate_prealloc_20261128/build_v5.py
/opt/.venv/bin/python /workspace/research/kda_system/gate_prealloc_20261128/validate_v5.py
```

正常 SGLang 接入：

```sh
PYTHONPATH=/workspace/research/kda_system/gate_prealloc_20261128/v5_plugin
AMX_KDA_UNIFIED_PLUGIN=1
AMX_UNIFIED_CORE=optimized
AMX_UNIFIED_SHADOW=0
```

独立卷积对照、真实 K3 层和 A3B serving prefill 的结果在服务器 `reports/kda_system/gate_prealloc_20261128/FUSED_PREFILL_V5_REPORT_CN.md`；Mac 副本在本目录。`direct_short_conv_fused_v2.cpp` 是新的 prefill 卷积实现；`kda_unified_v5.cpp` 仅把 prefill 调用切到该算子。

## v4：prefill gate/β 与 gated RMSNorm 共用工作区

## 实现

`kda_unified_v4.cpp` 保持一次 Python→C++ operator 调用和五段内部插桩。SGLang adapter `unified_runtime_v4.py` 在 prefill model forward 之前按本次 token 数和本地 KDA head 数调用 `reserve_forward_workspace`。工作区按调用线程保留容量，跨同一线程的顺序 KDA 层复用。

工作区只有两块完整的 FP32 `[tokens, heads, 128]` 张量：gate 生成先用它们，**同步** KDA recurrence 返回后，gated RMSNorm 再覆写它们。另有小型 mean、β、bias、factor 缓冲区。A3B 的 softplus 分支使用 `softplus_out`；K3 的 safe-gate sigmoid 分支在工作区原位计算；两者都不修改输入投影张量。输出仍是独立持有的 BF16 张量。首次扩容会预触页，属于首次 forward 的成本；稳态只检查容量。decode 沿用 v3 的实现，本轮没有做 decode 计时。

容量示例：A3B 1,286 tokens/H32 为 40.52 MiB；K3 1,024 tokens/H96 为 96.80 MiB。K3 相对 v3 只增加 0.42 MiB，因为原有两块 norm 缓冲区在 v4 被 gate 复用。这个修复是 CPU 侧张量生命周期和分配的工程实现，不归为 AMX KDA core 的学术设计贡献。

## Docker 构建、验证与接入

```sh
/opt/.venv/bin/python /workspace/research/kda_system/gate_prealloc_20261128/build_v4.py
/opt/.venv/bin/python /workspace/research/kda_system/gate_prealloc_20261128/validate_v4.py
```

正常 SGLang 服务：

```sh
PYTHONPATH=/workspace/research/kda_system/gate_prealloc_20261128
AMX_KDA_UNIFIED_PLUGIN=1
AMX_UNIFIED_CORE=optimized
AMX_UNIFIED_SHADOW=0
```

`validate_v4.py` 覆盖两种 core 的 10 个 prefill case，并逐位比较输出和两类状态。`k3_layer_pair_v4.py` 用真实 K3 layer0 权重，在一个进程中交错对比 v3/v4 operator 与完整 dense layer。`a3b_prefill_layer_v4.py` 用 A3B 真实 SGLang layer1 做 EXTEND-only 采样。详细结果与层级耗时分解见服务器 `reports/kda_system/gate_prealloc_20261128/REPORT_CN.md`、`LATENCY_BREAKDOWN_CN.md`；Mac 副本位于本目录。
