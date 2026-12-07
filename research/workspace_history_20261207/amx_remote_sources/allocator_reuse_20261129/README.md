# Bounded CPU activation pool for A3B serving

This is a baseline engineering fix for repeated large activation allocation and minor page faults. It keeps the GPU-flow KDA operator and MoE algorithms unchanged. The current startup plan is specific to `Kimi-Linear-48B-A3B-Instruct`, BF16, batch 1, and prefill chunks up to 4096 tokens.

Run inside the `amx-a3b-bench` Docker container with the project mounted at `/workspace`:

```sh
python /workspace/research/kda_system/allocator_reuse_20261129/build_pool.py
python /workspace/research/kda_system/allocator_reuse_20261129/test_pool.py
cd /workspace
AMX_LENGTH_LOADS=2 AMX_LENGTH_REPS=2 python research/kda_system/allocator_reuse_20261129/run_pool_sweep.py
python research/kda_system/allocator_reuse_20261129/run_e2e_correctness.py
```

`pool_plugin/sitecustomize.py` registers the custom CPU allocator before SGLang constructs the model. Model loading uses the upstream allocator; model construction reserves and touches the blocks in `plan.json`. The pool is active only inside model forward. A lock protects the free lists and active pointers. The MoE workspace from the existing baseline remains separate.

The plan was derived from the no-preallocation exploratory trace with `derive_plan.py`; it should be regenerated if tensor shapes, model configuration, or kernels change. Validation and limitations are in [ALLOCATOR_REUSE_REPORT.md](ALLOCATOR_REUSE_REPORT.md) and [E2E_CORRECTNESS_REPORT.md](E2E_CORRECTNESS_REPORT.md). Raw evidence is in `evidence/` and the reproducible aggregate is `results/summary.json`.
