# AMX KDA work rules

Read EXPERIMENT_STANDARD_CN.md before running experiments. Current user instructions determine scope and priorities. There is no default prefill/decode priority.

Use Docker for all builds, project execution, functional checks and benchmarks. Run only the smallest experiment needed for the current question. No implicit repeat-load/block campaigns, full matrices, A/A-triggered reruns or hypothetical order-effect checks. Stop when the question is answered or the user requests stopping.

Keep one canonical implementation in native/ and runtime/. Build outputs belong in ignored build/. Preserve prior implementations in Git history, not duplicate worktrees/directories. Separate valid results from historical or incomplete records. Report only measured and validated claims.

User stopped performance experiments on 2026-12-07. Do not resume or schedule them unless the user authorizes new experiments. Cleanup-related functional checks are permitted.
