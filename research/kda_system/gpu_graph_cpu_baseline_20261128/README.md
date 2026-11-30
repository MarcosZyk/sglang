# GPU-dataflow CPU baseline for the unified KDA operator

This is the baseline to use before any AMX-specific KDA redesign. It follows the
SGLang v0.5.23 FLA/Triton KDA path at commit
`297e54fd105e974cdf401e5b4d20253a22c16f90`. The CPU serving package is
SGLang 0.5.22. The baseline is our port, not an upstream native CPU KDA kernel
or a GPU timing measurement.

## Timed and functional boundary

The Python model keeps the existing input projection and output projection.
Between them, it calls `torch.ops.kda_gpu_graph_baseline.forward` once. The
C++ operator runs short causal depthwise convolution + SiLU, gate/β preparation,
the frozen GPU-flow KDA port, then gated RMSNorm. Its C64 core is hardwired to
`kda_gpu_port_v5::core`; no `kda_cache` optimized recurrence or tuned-pad
variant is loaded. The short convolution retains FP32 weights, produces BF16
values, and stores the last raw inputs as convolution state.

The core retains separate Q and K normalization, a global FP32 chunk prefix,
16-token diagonal blocks, the GPU `NT * H <= 256` small-grid branch, a full
merged inverse, materialized inverse/U/Z/weighted-key/delta tensors and state
snapshots, BV32 state work units, and an independent BV64 readout grid. Decode
uses the port's one-token BV32 recurrent organization. Stock AVX-512, ATen
reductions and oneDNN/AMX BF16 matrix primitives are CPU portability choices,
not the candidate redesign.

This is a **GPU-dataflow baseline**, not an instruction or launch-by-launch GPU
emulator. The GPU prefill gate activation and chunk cumsum share one Triton
launch; the present CPU wrapper activates gate/β before the port computes its
chunk prefix. The GPU gated RMSNorm uses one Triton kernel; the CPU wrapper
executes its arithmetic through ATen with reused FP32 workspace. The CPU decode
short convolution currently applies SiLU and BF16 conversion after the FP32
convolution buffer, whereas the GPU update kernel fuses them. These are
surrounding port implementation differences and must not be attributed to an
AMX recurrence redesign. Prefill convolution already fuses SiLU and BF16
writeout as in the GPU kernel.

## Build and verify

All project execution is in Docker. On the AMX server, with the project mounted
at `/workspace` in `amx-a3b-bench`:

```sh
sudo -n docker exec amx-a3b-bench /opt/.venv/bin/python /workspace/research/kda_system/gpu_naive_port_v5_20261111/build.py
sudo -n docker exec amx-a3b-bench /opt/.venv/bin/python /workspace/research/kda_system/gate_prealloc_20261128/build_conv_fused_v2.py
sudo -n docker exec amx-a3b-bench /opt/.venv/bin/python /workspace/research/kda_system/gpu_graph_cpu_baseline_20261128/build_baseline.py
sudo -n docker exec amx-a3b-bench /opt/.venv/bin/python /workspace/research/kda_system/gpu_graph_cpu_baseline_20261128/validate_baseline.py
```

For SGLang serving, set `PYTHONPATH=/workspace/research/kda_system/gpu_graph_cpu_baseline_20261128/plugin`
and `AMX_KDA_GPU_GRAPH_BASELINE=1`. The plugin owns selection; it does not
consult `AMX_UNIFIED_CORE`. Its current inference contract accepts ordinary
EXTEND and one-token-per-request DECODE with D=128, SiLU, sigmoid output gate,
unpacked valid cache slots, no physical token padding, and no speculative or
ReplaySSM state tracking. Unsupported modes fail explicitly.

The wrapper validation checks eight cases: ordinary/safe-gate prefill, prefix
continuation, W3/W4 convolution, A3B B1/B4 shapes, and B1/B4/A3B decode.
Outputs, convolution states, and KDA states match a staged CPU reference
bitwise. A trained Kimi-K3 layer0 smoke passed with output normalized RMS
0.00511 against the independent layer oracle. An A3B serving smoke completed
one 1,286-token prefill and one decode forward, with all 20 KDA layers calling
the baseline operator once. The frozen core's independent numerical and
SGLang frontend audit is in
`reports/kda_system/gpu_naive_port_v5_20261111/FINAL_AUDIT.json`.
See `BASELINE_REPORT_CN.md` and `evidence/` for receipts. The
instrumented prefill layer and core phase clocks are in
`BASELINE_LATENCY_BREAKDOWN_CN.md`; they are diagnostic absolute latencies,
not a paired benefit claim.

## Files and provenance

- `kda_gpu_graph_baseline.cpp`: single-entry operator and fixed core call.
- `unified_runtime_baseline.py` and `plugin/sitecustomize.py`: opt-in serving adapter.
- `validate_baseline.py`: staged CPU comparison.
- `reference_kda_gpu_port_v5.cpp`: review copy of the frozen core source;
  SHA256 `ebf196a798a209f595c90fcf8fb9bfa380408c1e8d407ea3eb71f19be574af67`.
  The server build uses the original at
  `research/kda_system/gpu_naive_port_v5_20261111/kda_gpu_port_v5.cpp`.
- `reference_SOURCE_MAPPING.md`, `reference_BASELINE_CONTRACT.md`, and
  `reference_PORTABILITY_REPAIRS.md`: source and fairness audit copies.

The current wrapper build receipt is under
`/workspace/.cache/torch_extensions/kda_gpu_graph_baseline_20261128/receipt.json`;
validation and serving smoke receipts are under
`/workspace/reports/kda_system/gpu_graph_cpu_baseline_20261128/`.
