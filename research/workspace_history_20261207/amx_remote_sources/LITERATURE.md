# Architectural KDA design on AMX

Updated 6 November 2026. Our position is a **practical architectural kernel design for KDA on Intel AMX**, enabling modern recurrent-attention inference to use CPU compute alongside finite GPU serving capacity.

KDA is used by Kimi Linear and the Kimi K3 vision–language decoder. The same operator handles text embeddings and projected image features. GPU implementations establish its chunk algorithm; this work designs its SIMD operand production, cache-backed AMX execution and multicore state mapping.

The design has three elements:

1. **Layout-native operand production:** contiguous 16×16 feedback/state transpose-and-pack and a paired reverse channel-gate scan directly construct AMX-compatible BF16 operands.
2. **Dependency-aware state partitioning:** disjoint outgoing value-row tasks expose parallelism, preserve recurrent stream order, and use focused workspace. The model accounts for repeated weighted-key construction.
3. **Model-guided chunk/row selection:** a frozen policy balances preparation reuse against task supply over 16 configurations, including ragged current-call geometry.

The standalone outgoing kernel includes all three. Integrated complete KDA/layer execution includes blocked incoming/delta preparation and paired scan at C32 with whole-head ownership, and a SIMD short-append path.

| Comparison | Position |
|---|---|
| Kimi Linear, FLA, FlashKDA | Same algorithm/operator, GPU execution. We design its AMX kernel mapping. |
| CACPU, NoMAD, SparAMX | CPU architectural optimization for softmax score/KV or sparse products. We target channel-gated KDA feedback and state updates. |
| Chorus, InfAMAX, SMEPilot | CPU/matrix-extension architecture foundations. We provide a KDA-specific AMX layout, state partition and cost model. |
| DAMP | GPU GDN/KDA state quantization. We retain FP32 state and optimize AMX chunk execution. |
| FSA/NSA | Architectural kernel-redesign precedent, including model-guided task sharing, for GPU sparse attention. |
| SGLang, llama.cpp, oneDNN | Serving interface, existing CPU recurrence and matrix-backend foundations. |

The inspected primary papers and pinned source paths did not identify a directly optimized AMX KDA kernel. The full review describes the inspected mechanisms and source depth rather than asserting exhaustive literature coverage.

The completed primary campaign contains 140 trained cells over seven token geometries, H12/24/48/96 and 32/48/64/80/96 cores. Against a conventional producer with identical focused workspace and exhaustive configuration tuning, the selected outgoing kernel achieves 1.159× geometric-mean speedup; the H96/32-core aggregate reaches 1.450×. Factorial experiments isolate each transformation, and complete-core/layer measurements evaluate their propagation. Historical 16-core results are superseded as the primary evidence. Complete A3B serving results remain in the ongoing campaign.

See the [full literature and positioning review](../../reports/kda_system/narrative_literature_20261106/LITERATURE_POSITION.md), its retrieval receipts and final citation inventory. Earlier implementation/source evidence is preserved in [the pinned novelty audit](../../reports/kda_amx/2026-11-03/novelty_assessment.json); architecture texts are in [the architecture review directory](../../reports/kda_system/architecture_review). InfAMAX is presently reviewed through verified metadata/abstract because its full text could not be retrieved.
