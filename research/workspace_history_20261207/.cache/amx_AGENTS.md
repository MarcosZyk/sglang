# Execution rules

Run project programs, scripts, dependency installations, builds, tests, and benchmarks inside Docker containers. Host execution is reserved for environment inspection and Docker orchestration. Use the local machine tools for filesystem access.

Work with the existing host CPU and kernel settings. This server has no active CPU isolation; a Docker CPU affinity setting does not reserve cores from other host workloads.

Use SGLang as the serving research baseline. Record exact image digests, source commits, model revisions, launch settings, and validation results. Do not describe smoke-test timings as research benchmark results.

Retry intermittent network failures. Record any registry or model mirror used.

## Result reporting

Lead KDA performance reviews with these seven metrics in this order: prefill-kernel, prefill-KDA-layer, e2e-prefill, decode-kernel, decode-KDA-layer, e2e-decode, e2e-total. Use the precise timer boundaries, paired aggregation, and batch caveats in research/kda_system/METRIC_CONTRACT.md. Report unavailable metrics as N/A and preserve raw phase clocks, output checks, and A/A controls.
