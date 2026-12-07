# Verified AMX KDA cache tuning (2026-11-11)

The selected numerical operator uses **C32**, a full **128-value correction row in eight ZMM registers**, coefficient-vector reuse, and direct incoming BF16 operand production. Its selector was frozen before confirmation. Original kda_flow.cpp and its binary remain unchanged.

At 64 balanced physical cores, five prescribed ServeGen geometries give **1.69–3.06x** complete-KDA prefill speedup over our faithful CPU port of pinned SGLang GPU KDA, with a **2.37x geometric mean**. The fixed-C64 tuned arm gives 2.22x. This cache round adds 1.17x over the preserved earlier AMX C64 path; source-copy controls isolate additional tuning at unchanged C64/C32.

## Evidence

Results are in reports/kda_system/cache_tuning_20261111/: REPORT.md, AGGREGATE.json, complete_operator.csv, stride_phase.csv, SELECTED_DESIGN.json, and SELECTED_RUNTIME_VALIDATION.json. Raw paired/, paired_confirm/, layout_phase/, and padding_confirm/ campaigns are preserved. CACHE_MODEL.md and CACHE_TUNING_LEDGER.md explain the decisions.

The primary reference is **our CPU port**, not an official native SGLang CPU KDA kernel. It retains the GPU graph's inverse/transformed tables, memory snapshots, stage interfaces, and grids, using standard CPU AMX support. Shared runtime fixes and output initialization apply fairly. Installed SGLang CPU is 0.5.22; GPU-source commit is 297e54fd105e974cdf401e5b4d20253a22c16f90.

Same-chunk register/panel/stride changes are bitwise equivalent. C64/C32 move rounding points, so output and committed state are checked under the 2% normalized-RMS criterion; the largest new benchmark discrepancy is 0.352%.

## Use the selected core

Run inside amx-a3b-bench with /workspace as cwd and LD_PRELOAD cleared. Establish balanced worker binding before importing Torch:

~~~python
import sys
sys.path.insert(0, "/workspace/research/kda_system")
from balanced_affinity import configure, verify
cpus = configure(64)
import torch
torch.set_num_threads(64)
torch.set_num_interop_threads(1)
from cache_tuning_20261111.selected_runtime import forward
out, state = forward(q, k, v, g, beta, states, indices, cu, phase="prefill")
~~~

Inputs: CPU BF16 QKV [T,H,128], activated FP32 log-decays [T,H,128], activated FP32 beta [T,H], canonical FP32 state [slot,H,128,128], and contiguous int32 indices/boundaries. Live state is committed in place; the wrapper does not reset serving state or alter processor settings. Decode appends at most one token/request. Mode7 retains existing SIMD execution for appends≤16; larger prefill uses C32.

Published numerical-core timings exclude Python metadata dispatch and upstream projections/raw-gate activation. They include normalization, packing, allocation, computation, and state commit.

## SGLang integration

In a **new process**, explicitly call:

~~~python
from cache_tuning_20261111.sglang_adapter_cache import install
kernel = install()
~~~

This preserves SGLang's actual extend method and installs the selected core at chunk/decode bindings. Raw-gate preparation and guards reuse the frozen shared adapter. Ten integration/API checks include actual SGLang extend/decode, trained ragged H32 input, and rejection before state mutation. Importing the module does not install anything; running servers were not patched.

## Cache conclusion

L1D: 48 KiB, 64 sets, 12 ways, 64-byte lines. L2: 2 MiB/core. A small panel can still have set conflicts; narrowing it also reduces vector chains and repeats coefficient traversal.

The same-pointer experiment fixes input and scratch addresses. At C128/value64, padding stride128→144 floats gives 1.09x solve gain (three-process range 1.08–1.09x). It has no useful full-width C32 benefit, so default padding is disabled. Compiler barriers also lacked a stable gain. PMU events were denied; no host setting changed.

Omitting output initialization caused a separate first-touch slowdown. Both primary schemes keep zero initialization; this shared support is not credited as an architectural gain.

## Reproduction

Timing scripts acquire the shared lock, pause only project standby containers, and restore them. Completed plans/sources/results are frozen; reruns need a new campaign directory. The accepted set has 13 geometry/core cells, three observations each, gated at 5% for both A/A identities. A rejected original cohort is preserved and replaced by its complete repeated cohort.

ServeGen supplies geometry; trained A3B layer0 operands repeat modulo4096 when needed. These are attention-operator measurements. Paper builders, figure/table exporters, reviewed PDF, and archived previous paper are in paper_revision/ and the matching report directory; the user-facing PDF is paper/main.pdf.
